"""Fast tests with fake models. Run: uv run --extra dev pytest -q"""

from __future__ import annotations

import asyncio
import contextlib
import time

import numpy as np
import pytest
import uvicorn

from bench.client import SimDevice, tone
from speaker.config import Config
from speaker.server import create_app
from speaker.session import Utterance, heard
from speaker.store import Store
from speaker.vad import TurnDetector, VadEvent

FAST = {"VAD_BACKEND": "energy", "STT_BACKEND": "fake", "LLM_BACKEND": "fake", "TTS_BACKEND": "fake", "DEBUG_HOOKS": "1",
        "END_OF_SPEECH_MS": "300", "FAKE_TTS_MS_PER_CHAR": "20"}


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    for k, v in FAST.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return Config()


@contextlib.asynccontextmanager
async def serve(cfg, port):
    server = uvicorn.Server(uvicorn.Config(create_app(cfg), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        yield f"ws://127.0.0.1:{port}/ws/device"
    finally:
        server.should_exit = True
        await task


async def idle_after(dev, t, timeout=30):
    return await dev.wait_for("state", after=t, pred=lambda d: d["state"] == "idle", timeout=timeout)


# ------------------------------------------------------------------ unit ---
def test_vad_start_end_and_stricter_while_speaking(cfg):
    det = TurnDetector(cfg)
    speech, silence = tone(0.6), np.zeros(int(16000 * 0.6), dtype=np.int16)
    quiet = (tone(0.6, dbfs=-38)).astype(np.int16)   # above idle threshold, below speaking threshold
    frames = lambda x: [x[i:i + 320] for i in range(0, len(x) - 319, 320)]

    events = [det.push(f).event for f in frames(speech) + frames(silence)]
    assert VadEvent.SPEECH_START in events and VadEvent.SPEECH_END in events

    det.reset()
    assert VadEvent.SPEECH_START in [det.push(f, speaker_active=False).event for f in frames(quiet)]
    det.reset()
    assert VadEvent.SPEECH_START not in [det.push(f, speaker_active=True).event for f in frames(quiet)]


def test_heard_counts_partial_sentence():
    a, b, c = (Utterance(i, t, np.zeros(1)) for i, t in enumerate(["One.", "Two is long.", "Three."]))
    a.played, b.started = True, True
    assert heard([a, b, c]) == "One. Two is long..."


def test_memory_retention_and_forget(tmp_path):
    s = Store(str(tmp_path / "db.sqlite"))
    s.add_fact("d1", "likes tea", retention_days=30)
    s.add_fact("d1", "old fact", retention_days=-1)   # already expired
    assert s.facts("d1") == ["likes tea"]
    assert s.purge_expired() == 1
    assert s.forget("d1") == 1 and s.facts("d1") == []


def test_invite_gate_for_remote_visitors(cfg):
    """With AUTH_REQUIRED=1 a visitor through the tunnel needs an invite; the invite link logs them in,
    their device visit is recorded per person, and revoking cuts access. (TestClient = a non-local client.)"""
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect as WSD
    cfg.AUTH_REQUIRED = True
    app = create_app(cfg)
    store = app.state.store
    code = store.add_invite("Minji")
    via_tunnel = {"x-forwarded-for": "203.0.113.7", "x-forwarded-proto": "https"}
    with TestClient(app, headers=via_tunnel, base_url="https://testserver") as c:   # browsers send Secure cookies over https only
        r = c.get("/")
        assert r.status_code == 401 and "invite" in r.text.lower()
        assert c.get("/static/app.js").status_code == 401
        assert c.get("/api/metrics").status_code == 401
        with pytest.raises(WSD):
            with c.websocket_connect("/ws/device"):
                pass
        assert c.get("/join/not-a-code", follow_redirects=False).status_code == 401
        r = c.get(f"/join/{code}", follow_redirects=False)
        assert r.status_code == 303 and "secure" in r.headers["set-cookie"].lower()
        assert c.get("/").status_code == 200 and c.get("/static/app.js").status_code == 200
        with c.websocket_connect("/ws/device", headers={"cookie": f"invite={code}"}) as ws:
            ws.send_text('{"type": "hello", "device_id": "web-test1"}')
            assert ws.receive_json()["type"] == "restored"
        report = store.invite_report()
        assert report[0][0] == "Minji" and report[0][3] == 1      # one person, one device
        assert store.revoke_invite(code)
        assert c.get("/").status_code == 401
        c.cookies.clear()
        r = c.post("/login", content=f"code={code}", headers={"content-type": "application/x-www-form-urlencoded"},
                   follow_redirects=False)
        assert r.status_code == 401                                 # revoked code no longer works


def test_kokoro_falls_back_to_say_when_model_files_are_missing(cfg, caplog):
    from speaker.tts import make_tts
    cfg.TTS_BACKEND, cfg.KOKORO_MODEL = "kokoro", "/nonexistent/kokoro.onnx"
    tts = make_tts(cfg)
    assert tts.name == "say"
    assert "Kokoro unavailable" in caplog.text


async def test_kokoro_synthesizes_speech_at_the_output_rate(cfg):
    from pathlib import Path
    if not Path(cfg.KOKORO_MODEL).exists():
        pytest.skip("Kokoro model not downloaded (python -m speaker.get_kokoro)")
    pytest.importorskip("kokoro_onnx")
    from speaker.tts import KokoroTTS
    tts = KokoroTTS(cfg.OUT_RATE, cfg.KOKORO_MODEL, cfg.KOKORO_VOICES, cfg.KOKORO_VOICE, cfg.KOKORO_SPEED)
    pcm = await tts.synth("The capital of France is Paris.")
    assert pcm.dtype == np.int16 and 0.5 < len(pcm) / cfg.OUT_RATE < 5 and np.abs(pcm).max() > 1000


def test_model_view_hides_bracket_markers_and_flags_the_interruption():
    from speaker.session import model_view
    hist = [{"role": "user", "content": "Tell me a story."},
            {"role": "assistant", "content": "Once upon a time... [interrupted by the user]"},
            {"role": "user", "content": "Stop. What time is it?"},
            {"role": "assistant", "content": "It is noon. [connection dropped; the rest was not heard yet]"},
            {"role": "assistant", "content": "Anything else? [resumed]"},
            {"role": "user", "content": "No."}]
    view = model_view(hist)
    assert not any("[" in (m["content"] or "") for m in view if m["role"] == "assistant")
    assert view[1]["content"] == "Once upon a time..."
    assert view[2]["content"] == "(I interrupted you.) Stop. What time is it?"
    assert view[5]["content"] == "No."
    assert hist[1]["content"].endswith("[interrupted by the user]")   # stored history is untouched


async def test_tool_call_with_null_optional_args_uses_defaults(cfg):
    """Found in the first real bench: qwen2.5:7b called summarize_past_sessions with {"limit": null} and int(None) crashed."""
    from speaker.session import Session, TurnState
    store = Store(cfg.db_path)
    s = Session("s1", "d1", cfg, store, None, None, None, lambda m: None)
    turn = TurnState(num=1, t_end_of_speech=time.time())
    out = await s._run_tool(turn, {"id": "c1", "name": "summarize_past_sessions", "args": {"limit": None}})
    assert not out.startswith("ERROR"), out
    await s._run_tool(turn, {"id": "c2", "name": "set_timer", "args": {"seconds": 0, "label": None}})
    await asyncio.gather(*s.jobs.values())
    job_result = store.q("select result from jobs")[0][0]
    assert job_result == "Your timer for 0 seconds is done.", job_result


# ------------------------------------------------------------ end to end ---
async def test_barge_in_keeps_only_what_was_heard(cfg):
    async with serve(cfg, 8811) as url:
        dev = SimDevice(url)
        await dev.connect()
        await dev.say(tone(0.8), "Tell me something long")
        await dev.wait_for("play_end", timeout=10)
        t = time.time()
        await dev.say(tone(0.8), "What time is it", wait=False)
        stop = await dev.wait_for("stop_audio", after=t, timeout=5)
        assert stop.t - t < 0.6
        await dev.wait_for("speech_end_sent", after=t)
        await idle_after(dev, time.time(), timeout=30)
        await dev.drop()
        await dev.connect()
        texts = [h["text"] for h in dev.history if h["role"] == "assistant"]
        assert any(x.endswith("[interrupted by the user]") and x.startswith("Here is a longer answer") for x in texts)
        assert "third point" not in texts[0]
        await dev.close()


async def test_interrupt_during_tool_call_records_cancellation(cfg):
    async with serve(cfg, 8812) as url:
        old = SimDevice(url)                      # an earlier session, so there is something to summarize
        await old.connect()
        await old.say(tone(0.8), "how far away is the moon")
        await idle_after(old, time.time(), timeout=30)
        await old.close()
        dev = SimDevice(url, device_id=old.device_id)
        await dev.connect()
        await dev.say(tone(0.8), "summarize my past sessions")
        await dev.wait_for("state", pred=lambda d: d["state"] == "tool", timeout=10)
        t = time.time()
        await dev.say(tone(0.8), "never mind", wait=False)
        await dev.wait_for("stop_audio", after=t, timeout=5)
        await dev.wait_for("audio", after=t, timeout=15)
        await dev.close()
    store = Store(cfg.db_path)
    msgs = store.history(dev.session_id)
    assert any(m["role"] == "tool" and m["content"].startswith("CANCELLED") for m in msgs)
    assert [m["content"] for m in msgs if m["role"] == "user"][-1] == "never mind"


async def test_network_drop_resumes_unheard_part(cfg):
    async with serve(cfg, 8813) as url:
        dev = SimDevice(url)
        await dev.connect()
        await dev.say(tone(0.8), "tell me something long")
        await dev.wait_for("play_end", timeout=10)
        await dev.drop()
        await asyncio.sleep(2.0)
        await dev.connect()
        first = await dev.wait_for("sentence", after=time.time() - 0.5, timeout=10)
        assert first.data["text"].startswith("Sorry, I lost the connection")
        later = [e.data["text"] for e in dev.events if e.kind == "sentence" and e.t >= first.t]
        await idle_after(dev, first.t)
        assert any("third point" in s for s in [e.data["text"] for e in dev.events if e.kind == "sentence" and e.t >= first.t])
        assert len(later) >= 1
        await dev.close()


async def test_context_survives_server_restart(cfg):
    async with serve(cfg, 8814) as url:
        dev = SimDevice(url)
        await dev.connect()
        await dev.say(tone(0.8), "remember I like filter coffee")
        await idle_after(dev, time.time(), timeout=20)
        await dev.close()
    async with serve(cfg, 8815) as url:  # brand-new process state, same database
        dev2 = SimDevice(url, device_id=dev.device_id)
        dev2.session_id = dev.session_id
        await dev2.connect()
        assert any("filter coffee" in h["text"] for h in dev2.history if h["role"] == "user")
        await dev2.close()


async def test_memory_needs_consent(cfg):
    async with serve(cfg, 8816) as url:
        dev = SimDevice(url)
        await dev.connect()
        await dev.say(tone(0.8), "remember my name is Anto")
        await idle_after(dev, time.time(), timeout=20)
        assert Store(cfg.db_path).facts(dev.device_id) == []
        await dev.ws.send('{"type": "consent", "allowed": true}')
        await dev.wait_for("consent", timeout=5)
        t = time.time()
        await dev.say(tone(0.8), "remember my name is Anto")
        await idle_after(dev, t, timeout=20)
        assert Store(cfg.db_path).facts(dev.device_id) == ["my name is Anto"]
        await dev.close()


async def test_false_barge_in_resumes_reply(cfg):
    async with serve(cfg, 8817) as url:
        dev = SimDevice(url)
        await dev.connect()
        await dev.say(tone(0.8), "tell me something long")
        await dev.wait_for("play_end", timeout=10)
        t = time.time()
        await dev.say(tone(0.5), "", wait=False)   # a cough: loud, but no words
        await dev.wait_for("stop_audio", after=t, timeout=5)
        resumed = await dev.wait_for("sentence", after=t, timeout=10)
        assert not resumed.data["text"].startswith("Sorry")  # silent resume, no apology
        await dev.close()


def test_funnel_counts_people_once_and_ignores_vanity():
    from discovery.funnel import funnel
    rows = [
        {"person": "r:a", "signal": "problem", "problem_tag": "cant-interrupt"},
        {"person": "r:a", "signal": "problem", "problem_tag": "cant-interrupt"},
        {"person": "r:b", "signal": "problem", "problem_tag": "cant-interrupt"},
        {"person": "r:b", "signal": "tried", "problem_tag": ""},
        {"person": "r:b", "signal": "returned", "problem_tag": ""},
        {"person": "gh:c", "signal": "star", "problem_tag": ""},
    ]
    f = funnel(rows)
    assert f["unique_people"] == 2 and f["people_with_problem"] == 2
    assert f["biggest_shared_problem"] == {"tag": "cant-interrupt", "people": 2}
    assert f["return_rate"] == 1.0 and f["ignored_vanity_signals"] == 1


def test_whisper_noise_phrases_are_not_speech():
    from speaker.session import is_speech_text
    assert not any(is_speech_text(x) for x in ["you", "You.", " Thank you. ", "", "Thanks for watching!"])
    assert all(is_speech_text(x) for x in ["What is the capital of France?", "ok", "stop"])


def test_vad_ignores_steady_room_noise(cfg):
    det = TurnDetector(cfg)
    fan = tone(8.0, freq=120, dbfs=-38)       # a loud, steady fan/AC hum
    frames = [fan[i:i + 320] for i in range(0, len(fan) - 319, 320)]
    events = [det.push(f).event for f in frames]
    # it may trigger once at the very start, but the noise floor adapts and it stops re-triggering
    late = events[len(events) // 2:]
    assert VadEvent.SPEECH_START not in late


async def test_noise_while_busy_does_not_cancel_the_request(cfg):
    async with serve(cfg, 8818) as url:
        old = SimDevice(url)
        await old.connect()
        await old.say(tone(0.8), "how far away is the moon")
        await idle_after(old, time.time(), timeout=30)
        await old.close()
        dev = SimDevice(url, device_id=old.device_id)
        await dev.connect()
        await dev.say(tone(0.8), "summarize my past sessions")
        await dev.wait_for("state", pred=lambda d: d["state"] == "tool", timeout=10)
        await dev.say(tone(0.3), "you", wait=False)     # Whisper's favourite word for noise
        await dev.wait_for("audio", timeout=15)
        await idle_after(dev, time.time(), timeout=30)
        await dev.close()
    msgs = Store(cfg.db_path).history(dev.session_id)
    assert not any(m["role"] == "tool" and m["content"].startswith("CANCELLED") for m in msgs)
    assert not any(m["role"] == "user" and m["content"] == "you" for m in msgs)


async def _talk_over_tool(cfg, port, utterance_s, said):
    """Start summarize_past_sessions, then talk for longer than the tool runs, so the tool finishes mid-utterance."""
    async with serve(cfg, port) as url:
        old = SimDevice(url)
        await old.connect()
        await old.say(tone(0.8), "how far away is the moon")
        await idle_after(old, time.time(), timeout=30)
        await old.close()
        dev = SimDevice(url, device_id=old.device_id)
        await dev.connect()
        await dev.say(tone(0.8), "summarize my past sessions")
        await dev.wait_for("state", pred=lambda d: d["state"] == "tool", timeout=10)
        await dev.say(tone(utterance_s), said, wait=False)
        await dev.wait_for("audio", timeout=20)
        await idle_after(dev, time.time(), timeout=30)
        await dev.close()
    store = Store(cfg.db_path)
    barge = [r[0] for r in store.q("select extra from metrics where name='barge_in' and session_id=?", (dev.session_id,))]
    held = store.q("select count(*) from metrics where name='tool_result_held_ms' and session_id=?", (dev.session_id,))[0][0]
    return store.history(dev.session_id), barge, held


async def test_words_after_a_fast_tool_finished_still_cancel_it(cfg):
    """Found in the real bench: the tool finished before the user's utterance ended, so the interruption was
    applied to the spoken answer instead of the tool. The finished result is now held until the words are known."""
    msgs, barge, held = await _talk_over_tool(cfg, 8819, 2.5, "never mind")
    assert held == 1
    assert any(m["role"] == "tool" and m["content"].startswith("CANCELLED") for m in msgs)
    assert [m["content"] for m in msgs if m["role"] == "user"][-1] == "never mind"
    assert barge and '"during_tool": true' in barge[0]


async def test_noise_while_tool_result_is_held_keeps_the_result(cfg):
    msgs, barge, held = await _talk_over_tool(cfg, 8820, 2.5, "you")
    assert held == 1 and not barge
    assert not any(m["role"] == "tool" and m["content"].startswith("CANCELLED") for m in msgs)
    assert any(m["role"] == "tool" and m["name"] == "summarize_past_sessions" for m in msgs)


def test_silero_ignores_non_speech(cfg, monkeypatch):
    monkeypatch.setenv("VAD_BACKEND", "silero")
    c = Config()
    rng = np.random.default_rng(0)
    for noise in (tone(2.0), (rng.standard_normal(32000) * 2500).astype(np.int16), tone(4.0, freq=120, dbfs=-30)):
        det = TurnDetector(c)
        assert det.silero is not None
        events = [det.push(noise[i:i + 320]).event for i in range(0, len(noise) - 319, 320)]
        assert VadEvent.SPEECH_START not in events


@pytest.mark.skipif(not __import__("pathlib").Path("bench/audio/q1.wav").exists(), reason="run bench.make_audio first")
def test_silero_detects_real_speech(cfg, monkeypatch):
    from bench.client import load_wav16k
    monkeypatch.setenv("VAD_BACKEND", "silero")
    det = TurnDetector(Config())
    x = np.concatenate([np.zeros(16000, np.int16), load_wav16k("bench/audio/q1.wav"), np.zeros(16000, np.int16)])
    events = [det.push(x[i:i + 320]).event for i in range(0, len(x) - 319, 320)]
    assert VadEvent.SPEECH_START in events and VadEvent.SPEECH_END in events
