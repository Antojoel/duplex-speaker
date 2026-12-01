"""Speech to text backends. All return (text, seconds_of_audio)."""

from __future__ import annotations

import asyncio
import logging

import numpy as np

log = logging.getLogger(__name__)


class STT:
    name = "base"

    async def warmup(self):
        pass

    async def transcribe(self, audio: np.ndarray, rate: int) -> str:
        raise NotImplementedError


class MlxWhisperSTT(STT):
    """Apple Silicon. Runs in a worker thread so the event loop keeps reading audio."""

    name = "mlx-whisper"

    def __init__(self, model: str):
        import mlx_whisper  # noqa: F401  (fail early if missing)

        self.model = model

    def _run(self, audio: np.ndarray) -> str:
        import mlx_whisper

        x = audio.astype(np.float32) / 32768.0
        out = mlx_whisper.transcribe(x, path_or_hf_repo=self.model, language="en", fp16=True,
                                     condition_on_previous_text=False, no_speech_threshold=0.6)
        return _keep_speech(out.get("segments") or [], out.get("text") or "")

    async def warmup(self):
        await asyncio.to_thread(self._run, np.zeros(16000, dtype=np.int16))

    async def transcribe(self, audio, rate):
        return await asyncio.to_thread(self._run, audio)


class FasterWhisperSTT(STT):
    name = "faster-whisper"

    def __init__(self, model: str):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model, compute_type="int8")

    def _run(self, audio):
        x = audio.astype(np.float32) / 32768.0
        segs, _ = self.model.transcribe(x, language="en", beam_size=1, vad_filter=False,
                                        condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs
                        if not (s.no_speech_prob > 0.6 and s.avg_logprob < -0.7)).strip()

    async def warmup(self):
        await asyncio.to_thread(self._run, np.zeros(16000, dtype=np.int16))

    async def transcribe(self, audio, rate):
        return await asyncio.to_thread(self._run, audio)


def _keep_speech(segments, fallback: str) -> str:
    """Whisper invents text for noise ("you", "thank you"). Drop segments it marks as likely no speech."""
    if not segments:
        return fallback.strip()
    kept = [s.get("text", "").strip() for s in segments
            if not (s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -0.7)]
    return " ".join(k for k in kept if k).strip()


class FakeSTT(STT):
    """For tests and the bench in fake mode: returns the next scripted transcript.

    The bench tells the server what it is about to say (debug hook), so the whole
    turn-taking path runs for real while the model is skipped.
    """

    name = "fake"

    def __init__(self, delay_s: float = 0.05):
        self.queue: list[str] = []
        self.delay_s = delay_s

    def expect(self, text: str):
        self.queue.append(text)

    async def transcribe(self, audio, rate):
        await asyncio.sleep(self.delay_s)
        return self.queue.pop(0) if self.queue else ""


def make_stt(cfg) -> STT:
    if cfg.STT_BACKEND == "mlx":
        return MlxWhisperSTT(cfg.MLX_WHISPER_MODEL)
    if cfg.STT_BACKEND == "faster":
        return FasterWhisperSTT(cfg.FASTER_WHISPER_MODEL)
    if cfg.STT_BACKEND == "fake":
        return FakeSTT()
    raise ValueError(f"unknown STT_BACKEND {cfg.STT_BACKEND}")
