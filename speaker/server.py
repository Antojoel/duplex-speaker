"""HTTP + WebSocket server.

  /                 the browser speaker (device UI)
  /ws/device        device link: binary = 20 ms int16 mic frames up / sentence audio down, text = JSON control
  /ws/body          state + speech envelope stream for the MuJoCo body (and any other display)
  /api/metrics      measured numbers (p50/p95) for the evidence report
  /api/memory       what the speaker remembers about a device (export)
  /api/debug/drop   force-close a device socket (bench, DEBUG_HOOKS=1 only)
  /join/{code}      invite link: sets the invite cookie (AUTH_REQUIRED=1), then the speaker page
  /login            invite code form (AUTH_REQUIRED=1)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from pathlib import Path

from urllib.parse import parse_qs

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .config import Config
from .llm import make_llm
from .metrics import summarize
from .session import Session
from .store import Store
from .stt import make_stt
from .tts import make_tts

log = logging.getLogger("speaker")
WEB = Path(__file__).resolve().parent.parent / "web"
INVITE_COOKIE = "invite"
INVITE_RECHECK_S = 10.0

LOGIN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>duplex-speaker: invite</title>
<style>body{{font-family:system-ui,sans-serif;max-width:26rem;margin:15vh auto;padding:0 1rem;line-height:1.5}}
input,button{{font:inherit;padding:.5rem .7rem}}input{{width:100%;box-sizing:border-box;margin:.5rem 0}}
.err{{color:#b3261e}}</style></head><body>
<h1>duplex-speaker</h1>
<p>This research prototype runs on one laptop, so it is invite-only. Open the link you were sent, or paste your code.</p>
<form method="post" action="/login"><input name="code" placeholder="invite code" autocomplete="off" autofocus>
<button>Continue</button></form><p class="err">{error}</p></body></html>"""


def create_app(cfg: Config | None = None, stt=None, llm=None, tts=None) -> FastAPI:
    cfg = cfg or Config()
    store = Store(cfg.db_path)
    stt = stt or make_stt(cfg)
    llm = llm or make_llm(cfg)
    tts = tts or make_tts(cfg)
    sessions: dict[str, Session] = {}
    bodies: set[WebSocket] = set()

    def publish_body(msg: dict):
        data = json.dumps(msg)
        for ws in list(bodies):
            asyncio.create_task(_safe_send(ws, data, bodies))

    async def janitor():
        while True:
            await asyncio.sleep(30)
            now = time.time()
            for sid, s in list(sessions.items()):
                if s.ws is None and s.offline_since and now - s.offline_since > cfg.SESSION_TTL_S and not s.jobs:
                    await s.close()
                    sessions.pop(sid, None)
            store.purge_expired()

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        n = store.purge_expired()
        log.info("purged %d expired facts; backends stt=%s llm=%s tts=%s", n, stt.name, llm.name, tts.name)
        for name, part in (("stt", stt), ("tts", tts), ("llm", llm)):   # llm last: its log line means "ready"
            t0 = time.time()
            try:
                await part.warmup()
                log.info("%s warm in %.1f s", name, time.time() - t0)
            except Exception as e:
                log.warning("%s warmup failed: %s", name, e)
        jan = asyncio.create_task(janitor())
        yield
        jan.cancel()
        for s in sessions.values():
            await s.close()
        await llm.aclose()

    app = FastAPI(title="duplex-speaker", lifespan=lifespan)
    app.state.cfg, app.state.store, app.state.sessions, app.state.stt = cfg, store, sessions, stt

    # ---- invites: with AUTH_REQUIRED=1, everything except /join and /login needs a valid invite cookie,
    # unless the request comes from this machine directly (no proxy in between: bench, MuJoCo body, curl).
    def is_local(conn) -> bool:
        h = conn.headers
        return (conn.client is not None and conn.client.host in ("127.0.0.1", "::1", "localhost")
                and "cf-connecting-ip" not in h and "x-forwarded-for" not in h)

    def invite_of(conn) -> str | None:
        code = conn.cookies.get(INVITE_COOKIE)
        return code if store.invite_name(code) else None

    def allowed(conn) -> bool:
        return not cfg.AUTH_REQUIRED or is_local(conn) or invite_of(conn) is not None

    @app.middleware("http")
    async def require_invite(request: Request, call_next):
        if allowed(request) or request.url.path in ("/login",) or request.url.path.startswith("/join/"):
            return await call_next(request)
        if request.url.path == "/":
            return HTMLResponse(LOGIN_PAGE.format(error=""), status_code=401)
        return JSONResponse({"error": "invite required"}, status_code=401)

    def welcome(request: Request, code: str):
        if not store.invite_name(code):
            return HTMLResponse(LOGIN_PAGE.format(error="That invite code is not valid."), status_code=401)
        resp = RedirectResponse("/", status_code=303)
        https = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
        resp.set_cookie(INVITE_COOKIE, code, max_age=cfg.INVITE_COOKIE_DAYS * 86400,
                        httponly=True, samesite="lax", secure=https)
        return resp

    @app.get("/join/{code}")
    async def join(request: Request, code: str):
        return welcome(request, code)

    @app.post("/login")
    async def login(request: Request):
        form = parse_qs((await request.body()).decode(errors="ignore"))
        return welcome(request, (form.get("code") or [""])[0].strip())

    @app.get("/")
    async def index():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.websocket("/ws/device")
    async def device_ws(ws: WebSocket):
        if not allowed(ws):
            await ws.close(code=4401)   # before accept: the browser sees the handshake refused
            return
        code = invite_of(ws) if cfg.AUTH_REQUIRED and not is_local(ws) else None
        await ws.accept()
        hello = json.loads(await ws.receive_text())
        if hello.get("type") != "hello":
            await ws.close(code=4000)
            return
        device_id = hello.get("device_id") or "anonymous"
        sid = hello.get("session_id")
        new = not sid or (sid not in sessions and store.get_session(sid) is None)
        if new:
            sid = sid or f"s-{int(time.time())}-{device_id[:6]}"
        session = sessions.get(sid)
        if session is None:  # new session, or restored from disk after a server restart
            session = Session(sid, device_id, cfg, store, stt, llm, tts, publish_body)
            sessions[sid] = session
        if session.ws is not None:  # same session opened twice: newest wins
            with contextlib.suppress(Exception):
                await session.ws.close(code=4001)
            session.detach(session.ws)
        store.touch_device(device_id, new_session=new)
        if code:
            store.record_visit(code, device_id)
        await session.attach(ws)
        checked = time.time()
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if code and time.time() - checked > INVITE_RECHECK_S:   # revoked while connected: hang up
                    checked = time.time()
                    if not store.invite_name(code):
                        await ws.close(code=4401)
                        break
                if msg.get("bytes") is not None:
                    await session.on_audio(msg["bytes"])
                elif msg.get("text") is not None:
                    await session.on_text(json.loads(msg["text"]))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            session.detach(ws)

    @app.websocket("/ws/body")
    async def body_ws(ws: WebSocket):
        if not allowed(ws):
            await ws.close(code=4401)
            return
        await ws.accept()
        bodies.add(ws)
        try:
            while True:
                await ws.receive_text()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            bodies.discard(ws)

    @app.get("/api/metrics")
    async def metrics(session_id: str | None = None, since: float | None = None):
        return JSONResponse(summarize(store, session_id, since))

    @app.get("/api/memory/{device_id}")
    async def memory(device_id: str):
        return {"device_id": device_id, "consent": store.device_consent(device_id), "facts": store.facts(device_id),
                "retention_days": cfg.MEMORY_RETENTION_DAYS}

    @app.post("/api/debug/drop/{session_id}")
    async def debug_drop(session_id: str):
        if not cfg.DEBUG_HOOKS:
            return JSONResponse({"error": "DEBUG_HOOKS disabled"}, status_code=403)
        s = sessions.get(session_id)
        if s and s.ws:
            await s.ws.close(code=4002)
            return {"dropped": True}
        return {"dropped": False}

    return app


async def _safe_send(ws, data, bodies):
    try:
        await ws.send_text(data)
    except Exception:
        bodies.discard(ws)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config()
    print(f"\n  duplex-speaker on http://{cfg.HOST}:{cfg.PORT}  (open it in Chrome)\n")
    uvicorn.run(create_app(cfg), host=cfg.HOST, port=cfg.PORT, log_level="warning")


if __name__ == "__main__":
    main()
