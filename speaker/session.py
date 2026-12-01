"""One conversation with one device.

The session owns the conversation, not the socket. A socket can drop and come
back; the session keeps the history, any running background jobs, and the part
of a reply the user has not heard yet.

Turn lifecycle (state broadcast to the device and the MuJoCo body):

    idle ──speech──▶ listening ──end of speech──▶ thinking ──▶ [tool] ──▶ speaking ──▶ idle
      ▲                  ▲                                                 │
      │                  └─────────────── barge-in (cancel + commit what was heard)
      └── offline (socket gone; turn keeps generating, audio is held for resume)
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import logging
import re
import struct
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from .tools import build_tools
from .vad import TurnDetector, VadEvent

log = logging.getLogger("speaker.session")

SYSTEM_PROMPT = """You are a voice assistant living in a small physical speaker.
You talk out loud, so answer in short spoken sentences (1 to 3 unless asked for more). No markdown, no lists, no emojis.
If the user's message starts with "(I interrupted you.)", they cut you off: do not repeat what you already said, respond to their new words.
If a tool result says CANCELLED, the user interrupted it; only retry if they still want it.
Use tools when they help. Long work (documents, timers) runs in the background: say you started it and keep talking.
You do not know the current time. Whenever the user asks for the time, call get_time first and read out its result; never guess it.
Never say you started a timer, a document or any other action unless you called the tool for it in this turn.
When the user asks about earlier or past sessions or conversations, call summarize_past_sessions.
Only store memories after the user has agreed to memory (set_memory_consent). Today is {today}.
{facts}"""

SENTENCE_END = re.compile(r"(.+?[.!?])(\s+|$)", re.S)
AUDIO_HDR = struct.Struct("<II")  # turn number, sentence seq


@dataclass
class Utterance:
    seq: int
    text: str
    pcm: np.ndarray
    sent: bool = False
    started: bool = False   # device began playing it
    played: bool = False    # device finished playing it


@dataclass
class TurnState:
    num: int
    t_end_of_speech: float
    out: list[Utterance] = field(default_factory=list)
    first_audio_at: float | None = None
    all_played: asyncio.Event = field(default_factory=asyncio.Event)
    tool_task: asyncio.Task | None = None
    tool_name: str | None = None
    holding_tool_result: bool = False   # tool done, waiting to learn if the user's words cancel it
    was_barge_in: bool = False
    measure: bool = True   # False for replays/announcements (no user speech to measure from)

    def heard_text(self) -> str:
        return heard(self.out)

    def unheard(self) -> list[Utterance]:
        return [u for u in self.out if not u.played]


class Session:
    def __init__(self, session_id, device_id, cfg, store, stt, llm, tts, publish_body):
        self.session_id, self.device_id = session_id, device_id
        self.cfg, self.store, self.stt, self.llm, self.tts = cfg, store, stt, llm, tts
        self.publish_body = publish_body
        self.tools = build_tools(self)
        self.detector = TurnDetector(cfg)
        self.ws = None
        self.state = "idle"
        self.turn_num = 0
        self.turn: TurnState | None = None
        self.turn_task: asyncio.Task | None = None
        self.jobs: dict[str, asyncio.Task] = {}
        self.announce_q: list[str] = []
        self.resume_pending: list[Utterance] = []
        self.last_interrupted: list[Utterance] = []
        self.offline_since: float | None = None
        self.speech_start_at: float | None = None
        self.interrupted_this_utterance = False
        # Set while the user is talking over a thinking/tool turn and _follow_up has not decided yet
        # (words -> cancel the turn, noise -> carry on). A finished tool's result is held until then.
        self.follow_up_decided: asyncio.Event | None = None
        self.tokens_in = self.tokens_out = self.tts_chars = 0
        self.stt_seconds = 0.0
        row = store.get_session(session_id)
        self.memory_consent = bool(row[1]) if row else store.device_consent(device_id)
        self.store.upsert_session(session_id, device_id, self.memory_consent)

    # ------------------------------------------------------------- plumbing --
    def metric(self, name, value, **extra):
        self.store.metric(self.session_id, self.device_id, name, value, **extra)
        log.info("metric %s=%.1f %s", name, value, extra or "")

    async def send(self, msg: dict):
        ws = self.ws
        if ws is None:
            return False
        try:
            await ws.send_text(json.dumps(msg))
            return True
        except Exception:
            return False

    async def set_state(self, state: str, **extra):
        if state == self.state and not extra:
            return
        self.state = state
        await self.send({"type": "state", "state": state, **extra})
        self.publish_body({"type": "state", "state": state, **extra})

    def set_consent(self, allowed: bool):
        self.memory_consent = allowed
        self.store.upsert_session(self.session_id, self.device_id, allowed)

    @property
    def busy(self) -> bool:
        return self.turn_task is not None and not self.turn_task.done()

    # ------------------------------------------------------- connection -----
    async def attach(self, ws):
        """A device (re)connected. Restore it to exactly where the conversation is."""
        reconnect = self.offline_since is not None
        offline_ms = (time.time() - self.offline_since) * 1000 if reconnect else 0
        self.ws = ws
        self.offline_since = None
        history = [{"role": m["role"], "text": m["content"]} for m in self.store.history(self.session_id)
                   if m["role"] in ("user", "assistant") and m.get("content")]
        await self.send({"type": "restored", "session_id": self.session_id, "reconnect": reconnect,
                         "history": history, "state": self.state, "memory_consent": self.memory_consent,
                         "facts": len(self.store.facts(self.device_id)), "out_rate": self.cfg.OUT_RATE,
                         "resume": bool(self.resume_pending) or (self.busy and any(not u.sent for u in self.turn.out))})
        self.publish_body({"type": "state", "state": self.state})
        if reconnect:
            self.metric("reconnect_offline_ms", offline_ms)
            self.metric("context_restored_turns", len(history))
        if self.busy and self.turn:
            await self._flush(self.turn)           # reply still being generated: just continue
        elif self.resume_pending:
            self._start_task(self._resume_turn())  # reply finished while offline: replay the unheard part
        else:
            self._maybe_announce()

    def detach(self, ws):
        if self.ws is not ws:
            return
        self.ws = None
        self.offline_since = time.time()
        self.detector.reset()
        self._decide_follow_up()  # the utterance will never end now; do not hold a tool result forever
        if self.turn:  # the device dropped its audio queue: anything not confirmed must be re-sent
            for u in self.turn.out:
                if not u.played:
                    u.sent = False
        self.publish_body({"type": "state", "state": "offline"})
        log.info("session %s offline", self.session_id)

    # ------------------------------------------------------------ messages ---
    async def on_text(self, msg: dict):
        t = msg.get("type")
        if t == "playing" and self.turn and self.turn.num == msg.get("turn"):
            for u in self.turn.out:
                if u.seq == msg.get("seq"):
                    u.started = True
        elif t == "played" and self.turn and self.turn.num == msg.get("turn"):
            for u in self.turn.out:
                if u.seq == msg.get("seq"):
                    u.played = True
            if self.turn.out and all(u.played for u in self.turn.out):
                self.turn.all_played.set()
        elif t == "consent":
            self.set_consent(bool(msg.get("allowed")))
            await self.send({"type": "consent", "allowed": self.memory_consent})
        elif t == "forget":
            n = self.store.forget(self.device_id)
            await self.send({"type": "forgot", "count": n})
        elif t == "text_input":  # typed message, same path as speech minus STT
            await self._interrupt_if_busy("typed")
            self._start_turn(None, time.time(), text=msg.get("text", ""))
        elif t == "debug_expect" and self.cfg.DEBUG_HOOKS and hasattr(self.stt, "expect"):
            self.stt.expect(msg.get("text", ""))

    async def on_audio(self, data: bytes):
        frame = np.frombuffer(data, dtype=np.int16)
        speaking = self.state == "speaking"
        res = self.detector.push(frame, speaker_active=speaking)
        if res.event == VadEvent.SPEECH_START:
            self.speech_start_at = time.time()
            if self.state == "speaking":
                # It is talking: stop the audio now (fast barge-in). If it was only noise, the reply resumes.
                self.interrupted_this_utterance = await self._interrupt_if_busy("barge_in")
                await self.set_state("listening")
            elif not self.busy:
                await self.set_state("listening")
            else:
                # thinking / tool: keep working until we know this sound contains words (see _follow_up),
                # but do not act on a tool result before that is decided (see _hold_tool_result)
                self.follow_up_decided = asyncio.Event()
        elif res.event in (VadEvent.SPEECH_END, VadEvent.TOO_LONG):
            decided = self.follow_up_decided
            if self.busy and not self.interrupted_this_utterance:
                asyncio.create_task(self._follow_up(res.audio, time.time(), decided))
            else:
                self._decide_follow_up(decided)  # the busy turn already ended; nothing to hold
                self._start_turn(res.audio, time.time())

    async def _follow_up(self, audio, t_end, decided: asyncio.Event | None = None):
        """Speech arrived while a turn was thinking or running a tool. Only cancel that turn
        if the new audio really contains words; a door, a cough or a TV in the room must not
        kill a request that is still in progress."""
        try:
            t0 = time.time()
            text = await self.stt.transcribe(audio, self.cfg.IN_RATE)
            self.stt_seconds += len(audio) / self.cfg.IN_RATE
            self.metric("stt_ms", (time.time() - t0) * 1000, audio_s=round(len(audio) / self.cfg.IN_RATE, 2))
            if not is_speech_text(text):
                self.metric("ignored_noise_while_busy", 1, heard=(text or "")[:40])
                if not self.busy:
                    await self.set_state("idle")
                return
            await self._interrupt_if_busy("follow_up")  # cancels a held tool result too (CANCELLED in history)
            self._start_turn(None, t_end, text=text)
        finally:
            self._decide_follow_up(decided)

    def _decide_follow_up(self, ev: asyncio.Event | None = None):
        """Release a held tool result. With no argument, releases whatever is pending (socket gone)."""
        ev = ev or self.follow_up_decided
        if ev is not None:
            ev.set()
        if self.follow_up_decided is ev:
            self.follow_up_decided = None

    async def _hold_tool_result(self, turn: TurnState):
        """The tool finished while the user was talking. Wait for _follow_up: if the user said words, this turn is
        cancelled here and the result is never used; if it was noise, the turn carries on with the result."""
        ev = self.follow_up_decided
        if ev is None or ev.is_set():
            return
        turn.holding_tool_result = True
        t0 = time.time()
        try:
            await asyncio.wait_for(ev.wait(), timeout=self.cfg.MAX_UTTERANCE_S + 5)
        except asyncio.TimeoutError:
            pass
        finally:
            turn.holding_tool_result = False
            self.metric("tool_result_held_ms", (time.time() - t0) * 1000, tool=turn.tool_name)

    # --------------------------------------------------------- interruption --
    async def _interrupt_if_busy(self, reason: str) -> bool:
        if not self.busy:
            return False
        t0 = time.time()
        turn = self.turn
        await self.send({"type": "stop_audio", "turn": turn.num if turn else -1, "reason": reason})
        self.publish_body({"type": "stop"})
        stop_ms = (time.time() - t0) * 1000
        in_tool = bool(turn and ((turn.tool_task and not turn.tool_task.done()) or turn.holding_tool_result))
        self.turn_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(asyncio.shield(self.turn_task), timeout=2.0)
        cancel_ms = (time.time() - t0) * 1000
        self.last_interrupted = turn.unheard() if turn else []
        self.metric("barge_in", 1, reason=reason, during_tool=in_tool, tool=turn.tool_name if in_tool else None)
        self.metric("barge_in_stop_sent_ms", stop_ms)
        self.metric("barge_in_cancel_ms", cancel_ms, during_tool=in_tool)
        return True

    # ------------------------------------------------------------------ turns -
    def _start_task(self, coro):
        self.turn_task = asyncio.create_task(coro)
        self.turn_task.add_done_callback(lambda t: t.cancelled() or t.exception() and log.error(
            "turn failed", exc_info=t.exception()))

    def _start_turn(self, audio, t_end, text: str | None = None):
        self.turn_num += 1
        self.turn = TurnState(self.turn_num, t_end)
        self.turn.was_barge_in = self.interrupted_this_utterance
        self.interrupted_this_utterance = False
        self._start_task(self._run_turn(self.turn, audio, text))

    def _llm_messages(self) -> list[dict]:
        facts = self.store.facts(self.device_id) if self.memory_consent else []
        sys = SYSTEM_PROMPT.format(
            today=dt.date.today().isoformat(),
            facts=("Known facts about the user: " + "; ".join(facts)) if facts else
            ("Memory consent: " + ("yes" if self.memory_consent else "not given yet")))
        hist = self.store.history(self.session_id)
        # working-memory window: last N user turns, never starting on an orphan tool message
        user_idx = [i for i, m in enumerate(hist) if m["role"] == "user"]
        start = user_idx[-self.cfg.HISTORY_TURNS] if len(user_idx) > self.cfg.HISTORY_TURNS else 0
        return [{"role": "system", "content": sys}] + model_view(hist[start:])

    async def _run_turn(self, turn: TurnState, audio, text):
        tool_specs = [t.spec() for t in self.tools.values()]
        committed_user = False
        spoken_this_round: list[Utterance] = []
        pending_tool_call = None
        try:
            await self.set_state("thinking")
            if text is None:
                t0 = time.time()
                text = await self.stt.transcribe(audio, self.cfg.IN_RATE)
                self.stt_seconds += len(audio) / self.cfg.IN_RATE
                self.metric("stt_ms", (time.time() - t0) * 1000, audio_s=round(len(audio) / self.cfg.IN_RATE, 2))
            text = (text or "").strip()
            if not is_speech_text(text):
                if text:
                    self.metric("ignored_noise", 1, heard=text[:40])
                # Noise or echo, not words. If it cut the speaker off, that was a false barge-in: resume.
                if turn.was_barge_in:
                    self.metric("false_barge_in", 1)
                    if self.last_interrupted:
                        self.resume_pending = self.last_interrupted
                        self.last_interrupted = []
                        await self._resume_turn(prefix=None)
                        return
                await self.set_state("idle")
                return
            await self.send({"type": "transcript", "role": "user", "text": text, "turn": turn.num})
            self.store.add_message(self.session_id, {"role": "user", "content": text})
            committed_user = True
            self.last_interrupted = []

            for _round in range(4):
                sentences: asyncio.Queue = asyncio.Queue()
                speaker = asyncio.create_task(self._speak_worker(turn, sentences, spoken_this_round))
                buf, full, calls = "", "", None
                t_llm = time.time()
                first_tok = None
                try:
                    async for ev in self.llm.stream(self._llm_messages(), tool_specs):
                        if ev["type"] == "text":
                            if first_tok is None:
                                first_tok = time.time()
                                self.metric("llm_first_token_ms", (first_tok - t_llm) * 1000)
                            buf += ev["delta"]
                            full += ev["delta"]
                            while (m := SENTENCE_END.match(buf)):
                                await sentences.put(m.group(1).strip())
                                buf = buf[m.end():]
                        elif ev["type"] == "tool_calls":
                            calls = ev["calls"]
                        elif ev["type"] == "done":
                            self.tokens_in += ev.get("tokens_in", 0)
                            self.tokens_out += ev.get("tokens_out", 0)
                    if buf.strip():
                        await sentences.put(buf.strip())
                    await sentences.put(None)
                    await speaker
                finally:
                    if not speaker.done():
                        speaker.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await speaker

                if not calls:
                    unheard = await self._wait_played(turn)
                    if unheard:  # connection dropped mid-reply: history holds only what was heard
                        content = (heard(spoken_this_round) + " [connection dropped; the rest was not heard yet]").strip()
                    else:
                        content = full.strip()
                    self.store.add_message(self.session_id, {"role": "assistant", "content": content})
                    spoken_this_round.clear()
                    break

                # --- tool round ---
                self.store.add_message(self.session_id, {"role": "assistant", "content": full.strip(), "tool_calls": calls})
                spoken_this_round.clear()
                for call in calls:
                    pending_tool_call = call
                    result = await self._run_tool(turn, call)
                    await self._hold_tool_result(turn)  # pending_tool_call is still set: a cancel here records CANCELLED
                    self.store.add_message(self.session_id, {"role": "tool", "tool_call_id": call["id"],
                                                             "name": call["name"], "content": result})
                    pending_tool_call = None

            await self.set_state("idle")
            self._report_cost()
            self._maybe_announce()
        except asyncio.CancelledError:
            # Barge-in or shutdown: commit exactly what the user heard, so the next turn has true context.
            if pending_tool_call is not None:
                self.store.add_message(self.session_id, {
                    "role": "tool", "tool_call_id": pending_tool_call["id"], "name": pending_tool_call["name"],
                    "content": "CANCELLED: the user interrupted while this tool was running."})
            elif committed_user:
                self.store.add_message(self.session_id, {
                    "role": "assistant", "content": (heard(spoken_this_round) + " [interrupted by the user]").strip()})
            if turn.tool_task and not turn.tool_task.done():
                turn.tool_task.cancel()
            raise
        except Exception as e:  # model/server error: say so instead of going silent
            log.exception("turn error")
            self.metric("turn_error", 1, error=str(e)[:200])
            await self.send({"type": "error", "message": str(e)[:200]})
            await self.set_state("idle")

    async def _run_tool(self, turn: TurnState, call: dict) -> str:
        tool = self.tools.get(call["name"])
        if tool is None:
            return f"ERROR: unknown tool {call['name']}"
        # Models often send optional params as null ({"limit": null}); drop them so the Python default applies.
        args = {k: v for k, v in (call.get("args") or {}).items() if v is not None}
        if tool.background:
            job_id = uuid.uuid4().hex[:6]
            self.store.add_job(job_id, self.session_id, tool.name, args)
            self.jobs[job_id] = asyncio.create_task(self._run_job(job_id, tool, args))
            await self.send({"type": "job", "job_id": job_id, "tool": tool.name, "status": "running"})
            return f"Started in the background as job {job_id}. Tell the user it is running; you will announce the result."
        await self.set_state("tool", tool=tool.name)
        t0 = time.time()
        turn.tool_name = tool.name
        turn.tool_task = asyncio.create_task(tool.handler(**args))
        try:
            result = await asyncio.wait_for(asyncio.shield(turn.tool_task), timeout=self.cfg.TOOL_TIMEOUT_S)
        except asyncio.TimeoutError:
            turn.tool_task.cancel()
            result = f"ERROR: {tool.name} timed out after {self.cfg.TOOL_TIMEOUT_S}s"
        except Exception as e:
            result = f"ERROR: {e}"
        self.metric("tool_ms", (time.time() - t0) * 1000, tool=tool.name)
        await self.set_state("thinking")
        return str(result)

    async def _run_job(self, job_id, tool, args):
        try:
            result = await tool.handler(**args)
            self.store.finish_job(job_id, "done", result)
        except asyncio.CancelledError:
            self.store.finish_job(job_id, "cancelled", "")
            raise
        except Exception as e:
            self.store.finish_job(job_id, "done", f"The {tool.name} job failed: {e}")
        self.jobs.pop(job_id, None)
        await self.send({"type": "job", "job_id": job_id, "tool": tool.name, "status": "done"})
        self._maybe_announce()

    def _maybe_announce(self):
        """Speak finished background jobs at the next quiet moment (also after a reconnect)."""
        busy_elsewhere = self.busy and self.turn_task is not asyncio.current_task()
        if busy_elsewhere or self.ws is None:
            return
        jobs = self.store.undelivered_jobs(self.session_id)
        if not jobs:
            return
        job_id, kind, result = jobs[0]
        self.store.mark_delivered(job_id)
        self.turn_num += 1
        self.turn = TurnState(self.turn_num, time.time(), measure=False)
        self._start_task(self._announce_turn(self.turn, result))

    async def _announce_turn(self, turn, text):
        try:
            await self._speak_list(turn, [text])
            self.store.add_message(self.session_id, {"role": "assistant", "content": text})
            await self.set_state("idle")
        except asyncio.CancelledError:
            self.store.add_message(self.session_id, {"role": "assistant", "content": turn.heard_text() + " [interrupted by the user]"})
            raise
        self._maybe_announce()

    async def _resume_turn(self, prefix: str | None = "Sorry, I lost the connection. As I was saying,"):
        """Replay the part of the last reply the user did not hear."""
        pending, self.resume_pending = self.resume_pending, []
        if not pending:
            return
        self.turn_num += 1
        turn = self.turn = TurnState(self.turn_num, time.time(), measure=False)
        texts = ([prefix] if prefix else []) + [u.text for u in pending]
        self.metric("resumed_sentences", len(pending))
        try:
            await self._speak_list(turn, texts)
            self.store.add_message(self.session_id, {"role": "assistant", "content": " ".join(u.text for u in pending) + " [resumed]"})
            await self.set_state("idle")
        except asyncio.CancelledError:
            self.store.add_message(self.session_id, {"role": "assistant", "content": turn.heard_text() + " [interrupted by the user]"})
            raise
        self._maybe_announce()

    async def _speak_list(self, turn, texts):
        q: asyncio.Queue = asyncio.Queue()
        for t in texts:
            q.put_nowait(t)
        q.put_nowait(None)
        await self._speak_worker(turn, q, [])
        await self._wait_played(turn)

    # ---------------------------------------------------------------- audio --
    async def _speak_worker(self, turn: TurnState, q: asyncio.Queue, spoken: list):
        while (text := await q.get()) is not None:
            t0 = time.time()
            pcm = await self.tts.synth(text)
            self.tts_chars += len(text)
            u = Utterance(len(turn.out), text, pcm)
            turn.out.append(u)
            spoken.append(u)
            turn.all_played.clear()
            if len(turn.out) == 1:
                self.metric("tts_first_ms", (time.time() - t0) * 1000)
            await self._flush(turn)

    async def _flush(self, turn: TurnState):
        """Send every synthesized-but-unsent sentence, in order. No-op while offline."""
        for u in turn.out:
            if u.sent:
                continue
            if self.ws is None:
                return
            await self.send({"type": "sentence", "turn": turn.num, "seq": u.seq, "text": u.text,
                             "samples": int(u.pcm.size)})
            try:
                await self.ws.send_bytes(AUDIO_HDR.pack(turn.num, u.seq) + u.pcm.tobytes())
            except Exception:
                return
            u.sent = True
            if turn.first_audio_at is None:
                turn.first_audio_at = time.time()
                if turn.measure:
                    self.metric("voice_to_voice_ms", (turn.first_audio_at - turn.t_end_of_speech) * 1000)
                await self.set_state("speaking")
            env = _envelope(u.pcm, self.cfg.OUT_RATE)
            self.publish_body({"type": "speak", "envelope": env, "hop_ms": 50})

    async def _wait_played(self, turn: TurnState) -> list[Utterance]:
        """Stay 'speaking' (and interruptible) until the device has played everything.
        Returns what is still unheard because the device went offline."""
        if not turn.out:
            return []
        remaining_s = sum(u.pcm.size for u in turn.out if not u.played) / self.cfg.OUT_RATE
        deadline = time.time() + remaining_s + 3.0
        while time.time() < deadline:
            if all(u.played for u in turn.out):
                return []
            if self.ws is None:
                break
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(turn.all_played.wait(), timeout=0.25)
        unheard = turn.unheard()
        if unheard and self.ws is None:
            # connection dropped: keep the unheard part and replay it on reconnect
            self.resume_pending = unheard
            self.metric("unheard_at_turn_end", len(unheard))
            return unheard
        if unheard:
            self.metric("unconfirmed_playback", len(unheard))
        return []

    def _report_cost(self):
        c = self.cfg
        cost = (self.tokens_in * c.PRICE_IN_PER_MTOK + self.tokens_out * c.PRICE_OUT_PER_MTOK) / 1e6 \
            + self.stt_seconds / 60 * c.PRICE_STT_PER_MIN + self.tts_chars * c.PRICE_TTS_PER_MCHAR / 1e6
        self.metric("session_cost_usd", cost, tokens_in=self.tokens_in, tokens_out=self.tokens_out,
                    stt_s=round(self.stt_seconds, 1), tts_chars=self.tts_chars)

    async def close(self):
        for t in [self.turn_task, *self.jobs.values()]:
            if t and not t.done():
                t.cancel()


# What Whisper typically "hears" in silence, breathing or room noise.
WHISPER_NOISE = {
    "you", "thank you", "thanks", "thank you very much", "thanks for watching", "thank you for watching",
    "bye", "bye bye", "the", "uh", "um", "hmm", "mm", "ah", "oh", "so", "i", "a",
    "subtitles by the amara org community", "please subscribe",
}


def is_speech_text(text: str | None) -> bool:
    norm = re.sub(r"[^a-z0-9 ]", "", (text or "").lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    return len(norm.replace(" ", "")) >= 2 and norm not in WHISPER_NOISE


INTERRUPTED = "[interrupted by the user]"
HISTORY_MARKERS = (INTERRUPTED, "[connection dropped; the rest was not heard yet]", "[resumed]")
INTERRUPTED_NOTE = "(I interrupted you.)"


def model_view(msgs: list[dict]) -> list[dict]:
    """History as the LLM should see it. The stored history keeps bracketed markers (UI, bench, tests), but when
    the model saw them at the end of its own replies it copied the style and wrote "[get_time]" as text instead of
    calling the tool. So: strip the markers from assistant text and tell the model about an interruption in plain
    words at the start of the user's next message."""
    out, note = [], False
    for m in msgs:
        content = m.get("content")
        if m["role"] == "assistant" and content:
            if INTERRUPTED in content:
                note = True
            for marker in HISTORY_MARKERS:
                content = content.replace(marker, "")
            m = {**m, "content": re.sub(r"\s+", " ", content).strip()}
        elif m["role"] == "user" and note:
            m = {**m, "content": f"{INTERRUPTED_NOTE} {content}"}
            note = False
        out.append(m)
    return out


def heard(utts) -> str:
    """What the user actually heard: finished sentences, plus the one cut off mid-way (marked with ...)."""
    parts = []
    for u in utts:
        if u.played:
            parts.append(u.text)
        elif u.started:
            parts.append(u.text.rstrip(".!?") + "...")
            break
    return " ".join(parts)


def _envelope(pcm: np.ndarray, rate: int, hop_ms: int = 50) -> list[float]:
    hop = rate * hop_ms // 1000
    n = max(1, pcm.size // hop)
    x = pcm[: n * hop].astype(np.float32).reshape(n, hop) / 32768.0
    rms = np.sqrt((x * x).mean(axis=1))
    return [round(float(min(1.0, v * 6)), 3) for v in rms]
