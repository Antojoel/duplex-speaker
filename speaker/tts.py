"""Text to speech backends. synth(text) -> int16 mono at cfg.OUT_RATE."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import wave

import numpy as np

log = logging.getLogger("speaker.tts")


class TTS:
    name = "base"

    async def synth(self, text: str) -> np.ndarray:
        raise NotImplementedError

    async def warmup(self):
        pass


class KokoroTTS(TTS):
    """Kokoro-82M through kokoro-onnx: a neural voice that runs in-process (no process start per sentence).
    Model files: see `uv run python -m speaker.get_kokoro`. Synthesis runs in a worker thread so the event
    loop keeps reading the mic while a sentence is being made."""

    name = "kokoro"

    def __init__(self, rate_hz: int, model_path: str, voices_path: str, voice: str, speed: float):
        from kokoro_onnx import Kokoro   # optional dependency: uv sync --extra kokoro
        self.rate_hz, self.voice, self.speed = rate_hz, voice, speed
        self.k = Kokoro(model_path, voices_path)

    def _synth_blocking(self, text: str) -> np.ndarray:
        samples, sr = self.k.create(text, voice=self.voice, speed=self.speed, lang="en-us")
        samples = np.asarray(samples, dtype=np.float32)
        if sr != self.rate_hz:   # Kokoro is 24 kHz, same as OUT_RATE by default; resample only if they differ
            n = int(round(len(samples) * self.rate_hz / sr))
            samples = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples)
        return (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)

    async def synth(self, text: str) -> np.ndarray:
        return await asyncio.to_thread(self._synth_blocking, text)

    async def warmup(self):
        await self.synth("Ready.")   # first call builds the ONNX session graph; keep it out of the first reply


class MacSayTTS(TTS):
    """macOS `say`. Fast, offline, zero setup. One process per sentence."""

    name = "say"

    def __init__(self, rate_hz: int, voice: str, wpm: int):
        self.rate_hz, self.voice, self.wpm = rate_hz, voice, wpm

    async def synth(self, text: str) -> np.ndarray:
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            proc = await asyncio.create_subprocess_exec(
                "say", "-v", self.voice, "-r", str(self.wpm),
                "-o", path, f"--data-format=LEI16@{self.rate_hz}", text,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, err = await proc.communicate()
            except asyncio.CancelledError:
                proc.kill()
                raise
            if proc.returncode in (-2, -15):   # interrupted by Ctrl+C / shutdown
                raise asyncio.CancelledError
            if proc.returncode != 0:
                raise RuntimeError(f"say failed: {err.decode(errors='ignore')}")
            with wave.open(path, "rb") as w:
                return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy()
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


class FakeTTS(TTS):
    """A soft tone whose length tracks the text (~55 ms per character), so
    playback timing, barge-in and resume behave like real speech."""

    name = "fake"

    def __init__(self, rate_hz: int, ms_per_char: float = 55.0, delay_s: float = 0.03):
        self.rate_hz, self.ms_per_char, self.delay_s = rate_hz, ms_per_char, delay_s

    async def synth(self, text: str) -> np.ndarray:
        await asyncio.sleep(self.delay_s)
        n = int(self.rate_hz * max(0.2, len(text) * self.ms_per_char / 1000))
        t = np.arange(n) / self.rate_hz
        return (0.08 * 32767 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def make_tts(cfg) -> TTS:
    if cfg.TTS_BACKEND == "kokoro":
        try:
            return KokoroTTS(cfg.OUT_RATE, cfg.KOKORO_MODEL, cfg.KOKORO_VOICES, cfg.KOKORO_VOICE, cfg.KOKORO_SPEED)
        except Exception as e:   # keep `say` as the fallback; the startup log names the backend actually used
            log.warning("Kokoro unavailable (%s); falling back to macOS say", e)
            return MacSayTTS(cfg.OUT_RATE, cfg.SAY_VOICE, cfg.SAY_RATE)
    if cfg.TTS_BACKEND == "say":
        return MacSayTTS(cfg.OUT_RATE, cfg.SAY_VOICE, cfg.SAY_RATE)
    if cfg.TTS_BACKEND == "fake":
        return FakeTTS(cfg.OUT_RATE, ms_per_char=cfg.FAKE_TTS_MS_PER_CHAR)
    raise ValueError(f"unknown TTS_BACKEND {cfg.TTS_BACKEND}")
