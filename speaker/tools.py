"""Tools the agent can call.

Two kinds:
  * foreground: the turn waits for the result (and can be interrupted mid-call:
    the task is cancelled and the history records that it was cancelled).
  * background: returns a job id immediately; the work runs on the session, not
    the socket, so it survives barge-ins and network drops. When it finishes,
    the speaker announces the result at the next quiet moment.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable


@dataclass
class Tool:
    name: str
    description: str
    params: dict
    handler: Callable[..., Awaitable[str]]
    background: bool = False

    def spec(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params,
                           "required": [k for k, v in self.params.items() if not v.get("optional")]}}}


def build_tools(session) -> dict[str, Tool]:
    s = session
    store, cfg = s.store, s.cfg

    async def get_time() -> str:
        return dt.datetime.now().strftime("It is %H:%M on %A %d %B %Y.")

    async def set_memory_consent(allowed: bool) -> str:
        s.set_consent(bool(allowed))
        return ("Memory is on. I will keep facts you ask me to remember for "
                f"{cfg.MEMORY_RETENTION_DAYS} days.") if allowed else "Memory is off. I will not store anything new."

    async def remember_fact(fact: str) -> str:
        if not s.memory_consent:
            return "NOT STORED: the user has not given consent to remember things. Ask them first."
        store.add_fact(s.device_id, fact.strip(), cfg.MEMORY_RETENTION_DAYS)
        return f"Stored: {fact.strip()}"

    async def recall_memory() -> str:
        facts = store.facts(s.device_id)
        return "Known facts: " + "; ".join(facts) if facts else "No stored facts for this user."

    async def forget_everything() -> str:
        n = store.forget(s.device_id)
        return f"Deleted {n} stored facts."

    async def summarize_past_sessions(limit: int = 3) -> str:
        ids = store.recent_sessions(s.device_id, exclude=s.session_id, limit=int(limit))
        if not ids:
            return "There are no earlier sessions to summarize."
        lines = []
        for sid in ids:
            for m in store.history(sid):
                if m["role"] in ("user", "assistant") and m.get("content"):
                    lines.append(f"{m['role']}: {m['content']}")
        text = "\n".join(lines[-80:])
        return await s.llm.complete([
            {"role": "system", "content": "Summarize these past conversations in 3 short spoken sentences."},
            {"role": "user", "content": text}])

    async def set_timer(seconds: int, label: str = "") -> str:
        await asyncio.sleep(int(seconds))
        name = f"{label} timer" if label and label.lower() != "timer" else "timer"
        return f"Your {name} for {int(seconds)} seconds is done."

    async def draft_document(topic: str, kind: str = "note") -> str:
        text = await s.llm.complete([
            {"role": "system", "content": f"Write a clear, concise {kind} in Markdown."},
            {"role": "user", "content": topic}])
        out_dir = Path(cfg.DATA_DIR) / "docs"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}.md"
        path.write_text(text)
        return f"The {kind} about {topic} is ready, saved as {path.name}."

    tools = [
        Tool("get_time", "Get the current local date and time. Always call this before telling the user the time; you cannot know it otherwise.",
             {}, get_time),
        Tool("set_memory_consent", "Turn long-term memory on or off after the user clearly says yes or no.",
             {"allowed": {"type": "boolean"}}, set_memory_consent),
        Tool("remember_fact", "Store a fact about the user for later sessions. Needs consent.",
             {"fact": {"type": "string"}}, remember_fact),
        Tool("recall_memory", "List the facts stored about this user.", {}, recall_memory),
        Tool("forget_everything", "Delete every stored fact about this user.", {}, forget_everything),
        Tool("summarize_past_sessions", "Summarize the user's previous conversations with the speaker.",
             {"limit": {"type": "integer", "optional": True}}, summarize_past_sessions),
        Tool("set_timer", "Start a timer for the given number of seconds. Call this whenever the user asks for a timer; "
             "a timer only exists if this tool was called. Runs in the background and announces itself when done.",
             {"seconds": {"type": "integer"}, "label": {"type": "string", "optional": True}}, set_timer, background=True),
        Tool("draft_document", "Write a document, email or note in the background and save it.",
             {"topic": {"type": "string"}, "kind": {"type": "string", "optional": True}}, draft_document, background=True),
    ]
    return {t.name: t for t in tools}
