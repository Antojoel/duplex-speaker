"""Streaming LLM backends with tool calling.

Internal message format (provider-neutral):
  {"role": "system"|"user"|"assistant", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "args"}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}

stream() yields:
  {"type": "text", "delta": str}
  {"type": "tool_calls", "calls": [{"id", "name", "args"}]}
  {"type": "done", "tokens_in": int, "tokens_out": int}
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from typing import AsyncIterator

import httpx


class LLM:
    name = "base"

    def stream(self, messages: list[dict], tools: list[dict]) -> AsyncIterator[dict]:
        raise NotImplementedError

    async def complete(self, messages: list[dict]) -> str:
        """Non-streaming helper used inside tools (summaries, drafts)."""
        out = []
        async for ev in self.stream(messages, []):
            if ev["type"] == "text":
                out.append(ev["delta"])
        return "".join(out).strip()

    async def aclose(self):
        pass

    async def warmup(self):
        pass


# ---------------------------------------------------------------- Ollama ----
class OllamaLLM(LLM):
    name = "ollama"

    def __init__(self, url: str, model: str):
        self.url, self.model = url.rstrip("/"), model
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5))

    async def warmup(self):
        """Load the model into memory at startup so the first question is not a 10 s cold start."""
        r = await self.http.post(f"{self.url}/api/generate", json={"model": self.model, "prompt": "", "keep_alive": "30m"})
        r.raise_for_status()

    @staticmethod
    def _to_ollama(messages):
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({
                    "role": "assistant", "content": m.get("content", ""),
                    "tool_calls": [{"function": {"name": c["name"], "arguments": c["args"]}} for c in m["tool_calls"]],
                })
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"], "tool_name": m["name"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    async def stream(self, messages, tools):
        body = {"model": self.model, "messages": self._to_ollama(messages), "stream": True,
                "keep_alive": "30m", "options": {"temperature": 0.4}}
        if tools:
            body["tools"] = tools
        calls = []
        async with self.http.stream("POST", f"{self.url}/api/chat", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message") or {}
                if msg.get("content"):
                    yield {"type": "text", "delta": msg["content"]}
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args or "{}")
                    calls.append({"id": uuid.uuid4().hex[:8], "name": fn.get("name"), "args": args})
                if chunk.get("done"):
                    if calls:
                        yield {"type": "tool_calls", "calls": calls}
                    yield {"type": "done", "tokens_in": chunk.get("prompt_eval_count", 0),
                           "tokens_out": chunk.get("eval_count", 0)}

    async def aclose(self):
        await self.http.aclose()


# ------------------------------------------------------- OpenAI-compatible ---
class OpenAILLM(LLM):
    """Any OpenAI-compatible /chat/completions endpoint (OpenAI, Groq, vLLM, llama.cpp server...)."""

    name = "openai"

    def __init__(self, base_url: str, model: str, api_key: str):
        self.base, self.model = base_url.rstrip("/"), model
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5),
                                      headers={"Authorization": f"Bearer {api_key}"} if api_key else {})

    @staticmethod
    def _to_openai(messages):
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    async def stream(self, messages, tools):
        body = {"model": self.model, "messages": self._to_openai(messages), "stream": True,
                "stream_options": {"include_usage": True}, "temperature": 0.4}
        if tools:
            body["tools"] = tools
        partial: dict[int, dict] = {}
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        async with self.http.stream("POST", f"{self.base}/chat/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    d = choice.get("delta", {})
                    if d.get("content"):
                        yield {"type": "text", "delta": d["content"]}
                    for tc in d.get("tool_calls") or []:
                        p = partial.setdefault(tc["index"], {"id": tc.get("id") or uuid.uuid4().hex[:8], "name": "", "args": ""})
                        fn = tc.get("function", {})
                        p["name"] += fn.get("name") or ""
                        p["args"] += fn.get("arguments") or ""
        if partial:
            yield {"type": "tool_calls", "calls": [
                {"id": p["id"], "name": p["name"], "args": json.loads(p["args"] or "{}")} for p in partial.values()]}
        yield {"type": "done", "tokens_in": usage.get("prompt_tokens", 0), "tokens_out": usage.get("completion_tokens", 0)}

    async def aclose(self):
        await self.http.aclose()


# -------------------------------------------------------------------- Fake ---
class FakeLLM(LLM):
    """Deterministic model for tests and fake-mode bench runs.

    Rules (checked on the last user message):
      "summar..."   -> calls summarize_past_sessions (a slow foreground tool)
      "timer N"     -> calls set_timer(N)
      "remember X"  -> calls remember_fact(X)
      otherwise     -> a long multi-sentence answer, streamed word by word
    After a tool result, it answers with one sentence about the result.
    """

    name = "fake"

    def __init__(self, token_delay_s: float = 0.02, first_token_s: float = 0.15):
        self.token_delay_s, self.first_token_s = token_delay_s, first_token_s

    async def _say(self, text):
        await asyncio.sleep(self.first_token_s)
        for w in re.findall(r"\S+\s*", text):
            yield {"type": "text", "delta": w}
            await asyncio.sleep(self.token_delay_s)

    async def stream(self, messages, tools):
        last = messages[-1]
        tool_names = {t["function"]["name"] for t in tools} if tools else set()
        if last["role"] == "tool":
            async for ev in self._say(f"Done. {last['content'][:120]}"):
                yield ev
        else:
            text = last["content"].lower()
            m_timer = re.search(r"timer (\d+)", text)
            if "summar" in text and "summarize_past_sessions" in tool_names:
                await asyncio.sleep(self.first_token_s)
                yield {"type": "tool_calls", "calls": [{"id": uuid.uuid4().hex[:8], "name": "summarize_past_sessions", "args": {"limit": 3}}]}
            elif m_timer and "set_timer" in tool_names:
                await asyncio.sleep(self.first_token_s)
                yield {"type": "tool_calls", "calls": [{"id": uuid.uuid4().hex[:8], "name": "set_timer", "args": {"seconds": int(m_timer.group(1)), "label": "test"}}]}
            elif text.startswith("remember") and "remember_fact" in tool_names:
                await asyncio.sleep(self.first_token_s)
                yield {"type": "tool_calls", "calls": [{"id": uuid.uuid4().hex[:8], "name": "remember_fact", "args": {"fact": last["content"][9:]}}]}
            else:
                answer = ("Here is a longer answer so there is time to interrupt me. "
                          "The first point is that a speaker must keep listening while it talks. "
                          "The second point is that an interruption should stop audio within a few hundred milliseconds. "
                          "The third point is that a dropped connection should not lose the conversation.")
                async for ev in self._say(answer):
                    yield ev
        yield {"type": "done", "tokens_in": sum(len(str(m.get("content", ""))) // 4 for m in messages), "tokens_out": 60}


def make_llm(cfg) -> LLM:
    if cfg.LLM_BACKEND == "ollama":
        return OllamaLLM(cfg.OLLAMA_URL, cfg.OLLAMA_MODEL)
    if cfg.LLM_BACKEND == "openai":
        return OpenAILLM(cfg.OPENAI_BASE_URL, cfg.OPENAI_MODEL, cfg.OPENAI_API_KEY)
    if cfg.LLM_BACKEND == "fake":
        return FakeLLM()
    raise ValueError(f"unknown LLM_BACKEND {cfg.LLM_BACKEND}")
