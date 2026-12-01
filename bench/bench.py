"""Reproducible scenarios that measure the things MUST accepts as "done":

  1. latency        voice-to-voice time over several questions
  2. barge_in       user talks over a long answer -> audio stops, context keeps only what was heard
  3. tool_interrupt user talks while a tool is running -> tool cancelled, new request answered
  4. network_drop   socket dies mid-answer -> reconnect, history intact, unheard part replayed
  5. job_survives   background timer started, network drops, result still announced after reconnect

Usage:
  uv run python -m bench.bench --mode fake            # starts its own server with fake models (CI, any machine)
  uv run python -m bench.bench --mode real            # against a running server with real models
Results go to bench/results/<timestamp>.json and .md
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import json
import os
import statistics
import time
from pathlib import Path

from .client import SimDevice, load_wav16k, tone

HERE = Path(__file__).resolve().parent
AUDIO = HERE / "audio"

PROMPTS = {
    "q1": "What is the capital of France?",
    "q2": "How far away is the moon?",
    "q3": "Give me one tip for better sleep.",
    "long": "Tell me a long story about a lighthouse keeper.",
    "interrupt": "Stop. What time is it?",
    "summarize": "Summarize my past sessions.",
    "timer": "Set a timer 3 seconds.",
}


def utter(key: str, fake: bool):
    if fake:
        return tone(1.2), PROMPTS[key]
    return load_wav16k(AUDIO / f"{key}.wav"), None


def history_tail(dev, n=4):
    return dev.history[-n:]


async def reconnect(dev, gap_s):
    await dev.drop()
    await asyncio.sleep(gap_s)
    t0 = time.time()
    await dev.connect()
    return (time.time() - t0) * 1000


# ------------------------------------------------------------- scenarios --
async def s_latency(url, fake):
    dev = SimDevice(url, fake=fake)
    await dev.connect()
    out = []
    for key in ("q1", "q2", "q3"):
        audio, text = utter(key, fake)
        await dev.say(audio, text)
        t_end = dev.find("speech_end_sent", after=0, pred=lambda d: True)
        t_end = [e for e in dev.events if e.kind == "speech_end_sent"][-1].t
        first = await dev.wait_for("audio", after=t_end, timeout=60)
        await dev.wait_for("state", after=first.t, pred=lambda d: d["state"] == "idle", timeout=120)
        out.append(round((first.t - t_end) * 1000))
    await dev.close()
    return {"voice_to_voice_ms": out, "median_ms": statistics.median(out),
            "note": "measured from the last mic frame of the question to the first reply audio; includes the end-of-speech wait"}


async def s_barge_in(url, fake):
    dev = SimDevice(url, fake=fake)
    await dev.connect()
    audio, text = utter("long", fake)
    await dev.say(audio, text)
    t_end = [e for e in dev.events if e.kind == "speech_end_sent"][-1].t
    first = await dev.wait_for("play_start", after=t_end, timeout=60)
    await asyncio.sleep(1.0)  # let it talk for a second
    audio2, text2 = utter("interrupt", fake)
    t_talk = time.time()
    await dev.say(audio2, text2, wait=False)
    stop = await dev.wait_for("stop_audio", after=t_talk, timeout=10)
    await dev.wait_for("speech_end_sent", after=t_talk, timeout=10)
    t_end2 = [e for e in dev.events if e.kind == "speech_end_sent"][-1].t
    reply = await dev.wait_for("audio", after=t_end2, timeout=60)
    await dev.wait_for("state", after=reply.t, pred=lambda d: d["state"] == "idle", timeout=120)
    gap = await reconnect(dev, 0.2)  # reconnect just to read back the stored history
    tail = history_tail(dev)
    interrupted = [m for m in tail if m["role"] == "assistant" and "[interrupted by the user]" in m["text"]]
    await dev.close()
    return {"talk_over_to_audio_stopped_ms": round((stop.t - t_talk) * 1000),
            "answered_new_request": True,
            "history_marks_interruption": bool(interrupted),
            "heard_before_interrupt": interrupted[0]["text"] if interrupted else None}


async def server_metrics_since(url, since):
    import httpx
    base = url.replace("ws", "http", 1).rsplit("/ws/device", 1)[0]
    async with httpx.AsyncClient() as c:
        return (await c.get(base + "/api/metrics", params={"since": since})).json()


async def s_tool_interrupt(url, fake):
    t_scenario = time.time()
    # summarize_past_sessions only does real work (an LLM call) if this device has an earlier session,
    # so give it one first. Without it the tool returns instantly and there is nothing to interrupt.
    first = SimDevice(url, fake=fake)
    await first.connect()
    audio, text = utter("q1", fake)
    await first.say(audio, text)
    await first.wait_for("state", after=time.time() - 0.1, pred=lambda d: d["state"] == "idle", timeout=120)
    await first.close()
    dev = SimDevice(url, device_id=first.device_id, fake=fake)
    await dev.connect()
    audio, text = utter("summarize", fake)
    await dev.say(audio, text)
    t_end = [e for e in dev.events if e.kind == "speech_end_sent"][-1].t
    try:
        tool = await dev.wait_for("state", after=t_end, pred=lambda d: d["state"] == "tool", timeout=30)
    except TimeoutError:
        await dev.close()
        return {"skipped": "the model did not call a tool for this request"}
    audio2, text2 = utter("interrupt", fake)
    t_talk = time.time()
    await dev.say(audio2, text2, wait=False)
    stop = await dev.wait_for("stop_audio", after=t_talk, timeout=10)
    await dev.wait_for("speech_end_sent", after=t_talk, timeout=10)
    t_end2 = [e for e in dev.events if e.kind == "speech_end_sent"][-1].t
    reply = await dev.wait_for("audio", after=t_end2, timeout=60)
    await dev.wait_for("state", after=reply.t, pred=lambda d: d["state"] == "idle", timeout=120)
    await dev.close()
    # The server knows whether the tool task was still running when it was cancelled; stop_audio alone does not
    # prove it (the tool may have finished or failed first and the interrupt hit the spoken reply).
    m = await server_metrics_since(url, t_scenario)
    during_tool = m["interruptions"]["during_tool_call"]
    return {"tool": tool.data.get("tool"), "talk_over_to_stop_ms": round((stop.t - t_talk) * 1000),
            "interrupted_during_tool": during_tool > 0,
            "tool_completed_ms": m["latency_ms"]["tool"]["max"],  # None when the tool was cancelled before finishing
            "new_request_answered": True}


async def s_network_drop(url, fake):
    dev = SimDevice(url, fake=fake)
    await dev.connect()
    audio, text = utter("q1", fake)  # one short exchange first, so there is context to restore
    await dev.say(audio, text)
    await dev.wait_for("state", after=time.time() - 0.1, pred=lambda d: d["state"] == "idle", timeout=120)
    audio, text = utter("long", fake)
    await dev.say(audio, text)
    t_end = [e for e in dev.events if e.kind == "speech_end_sent"][-1].t
    await dev.wait_for("play_end", after=t_end, timeout=60)  # first sentence heard
    heard_before = len([e for e in dev.events if e.kind == "play_end" and e.t >= t_end])
    restore_ms = await reconnect(dev, 3.0)
    t_back = time.time()
    resumed = await dev.wait_for("sentence", after=t_back - 0.5, timeout=30)
    await dev.wait_for("state", after=resumed.t, pred=lambda d: d["state"] == "idle", timeout=120)
    restored_turns = len(dev.history)
    await dev.close()
    return {"offline_s": 3.0, "socket_open_to_restored_ms": round(restore_ms),
            "history_turns_restored": restored_turns, "sentences_heard_before_drop": heard_before,
            "first_sentence_after_reconnect": resumed.data.get("text")}


async def s_job_survives(url, fake):
    dev = SimDevice(url, fake=fake)
    await dev.connect()
    audio, text = utter("timer", fake)
    await dev.say(audio, text)
    t_end = [e for e in dev.events if e.kind == "speech_end_sent"][-1].t
    try:
        job = await dev.wait_for("job", after=t_end, timeout=30)
    except TimeoutError:
        await dev.close()
        return {"skipped": "the model did not start a background job"}
    await dev.drop()
    await asyncio.sleep(5.0)  # the timer finishes while the device is offline
    await dev.connect()
    t_back = time.time()
    # Match the job's own result ("Your ... timer for N seconds is done."), not a replayed "I set the timer" sentence.
    ann = await dev.wait_for("sentence", after=t_back - 0.5,
                             pred=lambda d: "timer" in d.get("text", "").lower() and "is done" in d.get("text", "").lower(),
                             timeout=30)
    await dev.close()
    return {"job_id": job.data["job_id"], "announced_after_reconnect": True,
            "announcement": ann.data["text"], "reconnect_to_announcement_ms": round((ann.t - t_back) * 1000)}


SCENARIOS = {"latency": s_latency, "barge_in": s_barge_in, "tool_interrupt": s_tool_interrupt,
             "network_drop": s_network_drop, "job_survives": s_job_survives}


# ------------------------------------------------------------------ runner --
@contextlib.asynccontextmanager
async def fake_server(port):
    os.environ.update({"VAD_BACKEND": "energy", "STT_BACKEND": "fake", "LLM_BACKEND": "fake", "TTS_BACKEND": "fake", "DEBUG_HOOKS": "1",
                       "DATA_DIR": str(HERE / "results" / "fake-data"), "PORT": str(port)})
    import shutil
    shutil.rmtree(HERE / "results" / "fake-data", ignore_errors=True)
    import uvicorn
    from speaker.config import Config
    from speaker.server import create_app
    server = uvicorn.Server(uvicorn.Config(create_app(Config()), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)
    try:
        yield f"ws://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


async def run(mode, base, only):
    import httpx
    results, fake = {}, mode == "fake"
    t_start = time.time()
    async with (fake_server(8799) if fake else contextlib.nullcontext(base)) as http_base:
        ws_url = http_base.replace("http", "ws") + "/ws/device"
        for name, fn in SCENARIOS.items():
            if only and name not in only:
                continue
            t0 = time.time()
            try:
                results[name] = await asyncio.wait_for(fn(ws_url, fake), timeout=300)
            except Exception as e:
                results[name] = {"error": f"{type(e).__name__}: {e}"}
            results[name]["wall_s"] = round(time.time() - t0, 1)
            print(f"  {name:15s} {json.dumps(results[name])}")
        async with httpx.AsyncClient() as c:  # only this run's rows, not every session in the database
            server_metrics = (await c.get(http_base.replace("ws", "http") + "/api/metrics",
                                          params={"since": t_start})).json()
    return {"mode": mode, "when": dt.datetime.now().isoformat(timespec="seconds"),
            "scenarios": results, "server_metrics": server_metrics}


def to_markdown(r) -> str:
    s, m = r["scenarios"], r["server_metrics"]
    lines = [f"# Bench run ({r['mode']} mode, {r['when']})", ""]
    if r["mode"] == "fake":
        lines += ["> Fake mode: speech recognition, LLM and TTS are stand-ins with fixed delays. These numbers test the",
                  "> turn-taking, cancellation and recovery logic, not model speed. Run `--mode real` for real latency.", ""]
    lines += ["| Scenario | Result |", "|---|---|"]
    for k, v in s.items():
        lines.append(f"| {k} | `{json.dumps(v)}` |")
    lat = m["latency_ms"]["voice_to_voice"]
    it = m["interruptions"]
    rc = m["reconnects"]
    L = m["latency_ms"]
    stage = lambda k: f"p50 {L[k]['p50']} ms, p95 {L[k]['p95']} ms (n={L[k]['n']})"
    lines += ["", "## Server-side metrics (this run only)", "",
              f"- Voice-to-voice (server, end of speech detected -> first audio sent; excludes the end-of-speech wait): p50 {lat['p50']} ms, p95 {lat['p95']} ms (n={lat['n']})",
              f"- STT: {stage('stt')}",
              f"- LLM first token: {stage('llm_first_token')}",
              f"- TTS first sentence: {stage('tts_first_sentence')}",
              f"- Barge-ins: {it['barge_ins']} ({it['during_tool_call']} during a tool call), false barge-ins: {it['false_barge_ins']}",
              f"- Barge-in, stop sent: p50 {it['stop_sent_ms']['p50']} ms; turn fully cancelled: p50 {it['cancel_complete_ms']['p50']} ms",
              f"- Reconnects: {rc['count']}, context turns restored p50 {rc['context_restored_turns']['p50']}, sentences replayed {rc['resumed_sentences']}",
              f"- Session cost (last): ${m['cost']['last_session_cost_usd']}",
              f"- Errors: {m['errors']}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "real"], default="fake")
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    print(f"bench ({a.mode})")
    r = asyncio.run(run(a.mode, a.server, a.only))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}-{a.mode}.json").write_text(json.dumps(r, indent=2))
    (out / f"{stamp}-{a.mode}.md").write_text(to_markdown(r))
    print(f"\nwrote bench/results/{stamp}-{a.mode}.md")


if __name__ == "__main__":
    main()
