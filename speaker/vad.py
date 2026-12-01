"""Frame-level turn detection.

Two signals must agree before audio counts as speech: it is loud enough above the
room's tracked noise floor (energy), and a neural model (Silero VAD) says it is a
human voice. Energy VAD alone is used if Silero is not installed or VAD_BACKEND=energy.
Hysteresis on both. It is deliberately simple and fully inspectable: every
decision can be replayed from a WAV file (see bench/). The device does echo
cancellation (WebRTC AEC in the browser); here we add a second guard: while the
speaker is talking, the threshold is raised so leftover echo does not count as
a barge-in. Each threshold is in config, and false barge-ins are measured.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np


def frame_db(frame: np.ndarray) -> float:
    """RMS level of an int16 frame in dBFS."""
    if frame.size == 0:
        return -120.0
    x = frame.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    return 20.0 * np.log10(rms)


class SileroScorer:
    """Neural speech probability (Silero VAD v5/v6, ~1 ms per 32 ms chunk on CPU).

    Energy says "something is loud"; Silero says "that loud thing is a human voice".
    Its recurrent state follows the stream, so one scorer per device stream.
    """

    CHUNK = 512  # samples at 16 kHz

    def __init__(self):
        from pysilero_vad import SileroVoiceActivityDetector

        self.model = SileroVoiceActivityDetector()
        self.buf = np.zeros(0, dtype=np.int16)
        self.prob = 0.0

    def push(self, frame: np.ndarray) -> float:
        self.buf = np.concatenate([self.buf, frame])
        while self.buf.size >= self.CHUNK:
            self.prob = float(self.model.process_chunk(self.buf[: self.CHUNK].tobytes()))
            self.buf = self.buf[self.CHUNK:]
        return self.prob


class VadEvent(Enum):
    NONE = 0
    SPEECH_START = 1   # an utterance began (pre-roll included in the buffer)
    SPEECH_END = 2     # utterance complete, audio ready
    TOO_LONG = 3


@dataclass
class VadResult:
    event: VadEvent
    audio: np.ndarray | None = None   # full utterance on SPEECH_END / TOO_LONG
    db: float = -120.0


class TurnDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.frame_ms = cfg.FRAME_MS
        self.silero = None
        if cfg.VAD_BACKEND == "silero":
            try:
                self.silero = SileroScorer()
            except Exception as e:  # missing wheel etc.: keep working on energy alone, but say so
                import logging
                logging.getLogger("speaker.vad").warning("Silero VAD unavailable (%s); using energy VAD", e)
        self.prob = 0.0
        self.preroll: deque[np.ndarray] = deque(maxlen=max(1, cfg.PREROLL_MS // cfg.FRAME_MS))
        self.reset()

    noise_db = -70.0  # tracked room noise floor, kept across resets

    def reset(self):
        self.in_speech = False
        self.voiced_run_ms = 0
        self.silence_run_ms = 0
        self.buf: list[np.ndarray] = []
        self.preroll.clear()

    def threshold(self, speaker_active: bool) -> float:
        base = self.cfg.VAD_THRESHOLD_SPEAKING_DB if speaker_active else self.cfg.VAD_THRESHOLD_DB
        # speech must stand clearly above the room's own noise (fans, AC, traffic)
        return max(base, self.noise_db + self.cfg.VAD_MARGIN_DB)

    def _track_noise(self, db: float):
        # fall fast, rise slowly: follows the quiet parts of the room, ignores short loud sounds
        a = 0.2 if db < self.noise_db else 0.005
        self.noise_db += a * (db - self.noise_db)

    def start_ms(self, speaker_active: bool) -> int:
        # Interrupting the speaker needs more evidence than starting a fresh turn.
        return self.cfg.BARGE_IN_MS if speaker_active else self.cfg.SPEECH_START_MS

    def push(self, frame: np.ndarray, speaker_active: bool = False) -> VadResult:
        db = frame_db(frame)
        loud = db > self.threshold(speaker_active)
        if self.silero is not None:
            self.prob = self.silero.push(frame)
            need = self.cfg.SILERO_THRESHOLD_SPEAKING if speaker_active else self.cfg.SILERO_THRESHOLD
            voiced = loud and self.prob >= need
        else:
            voiced = loud

        if not self.in_speech:
            self._track_noise(db)
            self.preroll.append(frame)
            self.voiced_run_ms = self.voiced_run_ms + self.frame_ms if voiced else 0
            if self.voiced_run_ms >= self.start_ms(speaker_active):
                self.in_speech = True
                self.silence_run_ms = 0
                self.buf = list(self.preroll)
                self.preroll.clear()
                return VadResult(VadEvent.SPEECH_START, db=db)
            return VadResult(VadEvent.NONE, db=db)

        self.buf.append(frame)
        # once in speech, use the relaxed threshold so trailing words are not cut
        still_talking = db > self.threshold(False)
        if self.silero is not None:  # hysteresis: a lower bar to keep going than to start
            still_talking = still_talking and self.prob >= self.cfg.SILERO_THRESHOLD - 0.15
        if still_talking:
            self.silence_run_ms = 0
        else:
            self.silence_run_ms += self.frame_ms

        if self.silence_run_ms >= self.cfg.END_OF_SPEECH_MS:
            audio = np.concatenate(self.buf)
            self.reset()
            return VadResult(VadEvent.SPEECH_END, audio=audio, db=db)

        if len(self.buf) * self.frame_ms >= self.cfg.MAX_UTTERANCE_S * 1000:
            audio = np.concatenate(self.buf)
            self.reset()
            return VadResult(VadEvent.TOO_LONG, audio=audio, db=db)

        return VadResult(VadEvent.NONE, db=db)
