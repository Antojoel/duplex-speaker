"""All tunables in one place. Every value can be overridden with an env var of the same name."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path


def _env(name: str, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class Config:
    # --- backends ---------------------------------------------------------
    # stt: mlx | faster | fake      llm: ollama | openai | fake      tts: say | kokoro | fake
    STT_BACKEND: str = "mlx"
    LLM_BACKEND: str = "ollama"
    TTS_BACKEND: str = "say"
    MLX_WHISPER_MODEL: str = "mlx-community/whisper-large-v3-turbo"
    FASTER_WHISPER_MODEL: str = "small.en"
    OLLAMA_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "qwen2.5:7b"
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_API_KEY: str = ""
    SAY_VOICE: str = "Samantha"
    SAY_RATE: int = 190
    KOKORO_MODEL: str = "models/kokoro-v1.0.onnx"    # TTS_BACKEND=kokoro; fetch with python -m speaker.get_kokoro
    KOKORO_VOICES: str = "models/voices-v1.0.bin"
    KOKORO_VOICE: str = "af_heart"
    KOKORO_SPEED: float = 1.0

    # --- audio --------------------------------------------------------------
    IN_RATE: int = 16000          # device -> server, int16 mono
    OUT_RATE: int = 24000         # server -> device, int16 mono
    FRAME_MS: int = 20

    # --- turn taking ------------------------------------------------------
    VAD_BACKEND: str = "silero"          # silero (neural + energy) | energy
    SILERO_THRESHOLD: float = 0.5        # speech probability needed to start a turn
    SILERO_THRESHOLD_SPEAKING: float = 0.8  # stricter while the speaker talks (its own voice leaking in)
    VAD_THRESHOLD_DB: float = -42.0      # speech threshold while idle
    VAD_THRESHOLD_SPEAKING_DB: float = -34.0  # stricter while the speaker talks (residual echo guard)
    VAD_MARGIN_DB: float = 12.0          # speech must be this far above the tracked room noise
    SPEECH_START_MS: int = 160           # voiced audio needed to start an utterance
    BARGE_IN_MS: int = 220               # voiced audio needed to interrupt the speaker
    END_OF_SPEECH_MS: int = 650          # silence that ends an utterance
    PREROLL_MS: int = 300                # audio kept from before speech start
    MAX_UTTERANCE_S: int = 30

    # --- sessions & memory ------------------------------------------------
    DATA_DIR: str = "data"
    SESSION_TTL_S: int = 900             # how long a disconnected session stays resumable in RAM
    MEMORY_RETENTION_DAYS: int = 30      # persistent facts expire after this
    HISTORY_TURNS: int = 12              # working-memory window sent to the LLM
    TOOL_TIMEOUT_S: float = 20.0

    # --- cost model (per 1M tokens / per audio minute), used for session cost ---
    PRICE_IN_PER_MTOK: float = 0.15
    PRICE_OUT_PER_MTOK: float = 0.60
    PRICE_STT_PER_MIN: float = 0.006
    PRICE_TTS_PER_MCHAR: float = 15.0

    # --- server -------------------------------------------------------------
    HOST: str = "127.0.0.1"
    PORT: int = 8765
    DEBUG_HOOKS: bool = False            # enables /api/debug/* and transcript injection (tests/bench only)
    AUTH_REQUIRED: bool = False          # invite codes for anyone not on this machine (public link); see speaker/invite.py
    PUBLIC_URL: str = "http://127.0.0.1:8765"   # base of printed invite links, e.g. your tunnel's https address
    INVITE_COOKIE_DAYS: int = 30
    FAKE_TTS_MS_PER_CHAR: float = 55.0   # fake backend only: how long fake speech lasts

    def __post_init__(self):
        for f in fields(self):
            setattr(self, f.name, _env(f.name, getattr(self, f.name)))
        Path(self.DATA_DIR).mkdir(parents=True, exist_ok=True)

    @property
    def frame_samples(self) -> int:
        return self.IN_RATE * self.FRAME_MS // 1000

    @property
    def db_path(self) -> str:
        return str(Path(self.DATA_DIR) / "speaker.db")
