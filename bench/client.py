"""A simulated speaker device that talks the same protocol as the browser.

It streams 20 ms mic frames in real time (silence when not "talking"), plays the
reply audio in real time (it just waits the audio's duration), confirms each
sentence after playing it, stops instantly on stop_audio, and can drop and
restore its connection. Every event is timestamped so the bench can measure
what a user would experience.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import struct
import time
import uuid
import wave
from dataclasses import dataclass, field

import numpy as np
import websockets

HDR = struct.Struct("<II")
IN_RATE = 16000
FRAME = IN_RATE * 20 // 1000


def tone(seconds: float, freq=300.0, dbfs=-20.0) -> np.ndarray:
    """Synthetic 'speech' for fake mode: loud enough to cross the VAD threshold."""
    t = np.arange(int(IN_RATE * seconds)) / IN_RATE
    amp = 10 ** (dbfs / 20) * 32767 * np.sqrt(2)
    return (amp * np.sin(2 * np.pi * freq * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(np.int16)


def load_wav16k(path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == IN_RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, \
            f"{path} must be 16 kHz mono int16 (use bench/make_audio.py)"
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy()


@dataclass
class Event:
    t: float
    kind: str
    data: dict = field(default_factory=dict)


class SimDevice:
    def __init__(self, url: str, device_id: str | None = None, fake: bool = True):
        self.url = url
        self.device_id = device_id or "bench-" + uuid.uuid4().hex[:6]
        self.session_id: str | None = None
        self.fake = fake
        self.ws = None
        self.events: list[Event] = []
        self.out_rate = 24000
        self.state = "idle"
        self._mic: list[np.ndarray] = []
        self._play_q: asyncio.Queue = asyncio.Queue()
        self._pending_text: dict[tuple, str] = {}
        self._tasks: list[asyncio.Task] = []
        self.speech_done = asyncio.Event()
        self.offline = False
        self.history: list[dict] = []

    # ------------------------------------------------------------ helpers --
    def log(self, kind, **data):
        self.events.append(Event(time.time(), kind, data))

    def find(self, kind, after=0.0, pred=lambda d: True):
        for e in self.events:
            if e.kind == kind and e.t >= after and pred(e.data):
                return e
        return None

    async def wait_for(self, kind, after=0.0, pred=lambda d: True, timeout=30.0):
        end = time.time() + timeout
        while time.time() < end:
            if (e := self.find(kind, after, pred)):
                return e
            await asyncio.sleep(0.01)
        raise TimeoutError(f"no '{kind}' event within {timeout}s")

    # ------------------------------------------------------- connection ----
    async def connect(self):
        self.ws = await websockets.connect(self.url, max_size=None)
        await self.ws.send(json.dumps({"type": "hello", "device_id": self.device_id, "session_id": self.session_id}))
        self.offline = False
        self.log("socket_open")
        self._tasks = [asyncio.create_task(self._recv()), asyncio.create_task(self._mic_loop()),
                       asyncio.create_task(self._player())]
        await self.wait_for("restored", after=self.events[-1].t)

    async def drop(self):
        """Simulate the network going away: the socket dies and local playback stops."""
        self.offline = True
        self.log("drop")
        for t in self._tasks:
            t.cancel()
        with contextlib.suppress(Exception):
            await self.ws.close()
        self._drain_playback()

    async def close(self):
        await self.drop()

    def _drain_playback(self):
        while not self._play_q.empty():
            self._play_q.get_nowait()

    async def _recv(self):
        try:
            async for msg in self.ws:
                if isinstance(msg, bytes):
                    turn, seq = HDR.unpack(msg[:8])
                    pcm = np.frombuffer(msg[8:], dtype=np.int16)
                    self.log("audio", turn=turn, seq=seq, samples=pcm.size)
                    await self._play_q.put((turn, seq, pcm.size))
                    continue
                m = json.loads(msg)
                t = m.get("type")
                if t == "restored":
                    self.session_id = m["session_id"]
                    self.out_rate = m.get("out_rate", 24000)
                    self.history = m.get("history", [])
                elif t == "state":
                    self.state = m["state"]
                elif t == "stop_audio":
                    self._drain_playback()
                    if self._current_play:
                        self._current_play.cancel()
                self.log(t, **{k: v for k, v in m.items() if k != "type"})
        except (websockets.ConnectionClosed, asyncio.CancelledError):
            pass

    _current_play: asyncio.Task | None = None

    async def _player(self):
        try:
            while True:
                turn, seq, samples = await self._play_q.get()
                self.log("play_start", turn=turn, seq=seq)
                with contextlib.suppress(Exception):
                    await self.ws.send(json.dumps({"type": "playing", "turn": turn, "seq": seq}))
                self._current_play = asyncio.create_task(asyncio.sleep(samples / self.out_rate))
                try:
                    await self._current_play
                except asyncio.CancelledError:
                    if self.offline:
                        raise
                    self.log("play_stopped", turn=turn, seq=seq)
                    continue
                self.log("play_end", turn=turn, seq=seq)
                with contextlib.suppress(Exception):
                    await self.ws.send(json.dumps({"type": "played", "turn": turn, "seq": seq}))
        except asyncio.CancelledError:
            pass

    async def _mic_loop(self):
        silence = np.zeros(FRAME, dtype=np.int16).tobytes()
        nxt = time.perf_counter()
        try:
            while True:
                if self._mic:
                    chunk = self._mic[0][:FRAME]
                    self._mic[0] = self._mic[0][FRAME:]
                    if self._mic[0].size == 0:
                        self._mic.pop(0)
                        self.log("speech_end_sent")
                        self.speech_done.set()
                    if chunk.size < FRAME:
                        chunk = np.pad(chunk, (0, FRAME - chunk.size))
                    data = chunk.tobytes()
                else:
                    data = silence
                await self.ws.send(data)
                nxt += 0.02
                await asyncio.sleep(max(0, nxt - time.perf_counter()))
        except (websockets.ConnectionClosed, asyncio.CancelledError):
            pass

    # ------------------------------------------------------------ actions --
    async def say(self, audio: np.ndarray, text_for_fake: str | None = None, wait=True):
        """Talk into the mic. In fake mode the server is told the transcript in advance."""
        if self.fake and text_for_fake is not None:
            await self.ws.send(json.dumps({"type": "debug_expect", "text": text_for_fake}))
        self.speech_done.clear()
        self.log("speech_start_sent")
        self._mic.append(audio)
        if wait:
            await self.speech_done.wait()
