# duplex-speaker

A voice speaker prototype that **keeps listening while it talks**, can be **interrupted in the middle of a tool call**,
and **picks the conversation back up after the network drops**. Everything runs locally on a Mac, and every one of
those behaviours is measured by a reproducible bench, including what still fails.

```
 Chrome tab = the speaker device                      Python server (asyncio)
 ┌───────────────────────────────┐   WebSocket   ┌────────────────────────────────────────────────┐
 │ mic → WebRTC echo cancel +    │ ─ 20 ms PCM ─▶│ turn detector: Silero VAD + energy above the    │
 │   noise suppression → 16 kHz  │               │   room noise, stricter while it is speaking     │
 │ LED ring · mic/out meters     │◀─ sentence ───│ STT (mlx-whisper) → LLM (Ollama, streaming,     │
 │ plays sentences, confirms     │    audio      │   tool calls) → sentences → TTS (Kokoro / say)  │
 │   each one ("playing/played") │               │ session: history, jobs, unheard audio (SQLite)  │
 │ stops instantly on barge-in   │◀─ stop_audio ─│ telemetry: latency, barge-ins, reconnects, cost │
 │ auto-reconnect, same session  │               └──────────────────────┬─────────────────────────┘
 └───────────────────────────────┘                             /ws/body │ state + speech envelope
                                                   ┌────────────────────▼────────────────────┐
                                                   │ MuJoCo speaker: LED ring, woofer cone,  │
                                                   │ top plate that leans in while listening │
                                                   └─────────────────────────────────────────┘
```

## Results at a glance

Recommended setup, all five bench scenarios in one run (`bench/results/20261201-113141-real.md`:
qwen2.5:14b, Kokoro TTS, mlx-whisper large-v3-turbo, Silero VAD, MacBook Pro Apple Silicon):

| Scenario | Result |
|---|---|
| Talk over a reply → audio stopped | 379 ms; new request answered; history keeps only what was heard |
| Interrupt during a tool call | tool cancelled while running (`interrupted_during_tool: true`), new request answered |
| Network drop 3 s → restored | 15 ms after the socket reopened; 4 turns of history restored; "Sorry, I lost the connection. As I was saying," |
| Background timer while offline | announced 6265 ms after reconnect |
| Voice-to-voice, **server-side** (end of speech detected → first audio; excludes the end-of-speech wait) | p50 2559.7 ms, p95 5939.3 ms (n=9) |
| Voice-to-voice, **client-side** (last mic frame → first audio; includes the 650 ms end-of-speech wait) | 7733, 3633, 4284 ms; median 4284 ms (n=3; the first is the first request to a freshly loaded model) |

**Before and after** (one variable changed, 5 alternating rounds each, server restarted for every run):

| Change | Before | After | Tradeoff |
|---|---|---|---|
| TTS `say` → Kokoro | first sentence p50 1435.9 ms; voice-to-voice server-side p50 3311.9 ms (n=25) | first sentence p50 983.8 ms; voice-to-voice server-side p50 2568.4 ms (n=25) | Kokoro's time grows with sentence length; adds two model files (325,532,387 + 28,214,398 bytes) |
| `END_OF_SPEECH_MS` 650 → 450 | client-side p50 2954.0 ms (n=15) | client-side p50 2835.0 ms (n=15) | 119 ms faster, within run-to-run noise; more risk of cutting people off (not measured) |

The full log of every run, with file names and method, is in [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

## What it handles, and where

| Requirement | How it works | Where |
|---|---|---|
| Keeps listening while it speaks | The mic streams the whole time. A frame counts as speech only if it is loud enough above the tracked room noise **and** Silero VAD says it is a human voice. While the speaker talks, both bars go up (`SILERO_THRESHOLD_SPEAKING`, `VAD_THRESHOLD_SPEAKING_DB`, `BARGE_IN_MS`) so leftover echo is not taken as speech | `speaker/vad.py` |
| Barge-in | On speech start during a reply: `stop_audio` to the device, the turn is cancelled, and history keeps **only what the user heard** (the device confirms each sentence it played; a sentence cut off mid-way is stored with `...`) | `session.py: _interrupt_if_busy, heard()` |
| Interruption mid tool call | Speech during a tool call is transcribed first, so a cough cannot cancel a request. If it has words, the tool is cancelled (or, if it already finished, its result is held and dropped) and history gets a `CANCELLED` tool result | `session.py: _follow_up, _hold_tool_result, _run_tool` |
| False barge-in (cough, door) | If the interrupting audio has no words, the reply resumes from the unheard sentence; counted as `false_barge_in` | `session.py: _run_turn` |
| Context restored after a network drop | The session belongs to the conversation, not the socket. On reconnect the device gets the history; the unheard part of a reply is replayed with "Sorry, I lost the connection. As I was saying..." | `session.py: attach, detach, _resume_turn` |
| Survives a server restart | History, consent, facts and jobs are in SQLite; a device reconnecting with the same session id is restored from disk | `store.py` |
| Background tools | Long work (`draft_document`, `set_timer`) runs as a job owned by the session; it survives barge-ins and drops and is announced at the next quiet moment | `tools.py`, `session.py: _run_job, _maybe_announce` |
| Memory with consent and retention | Working memory is the last N turns. Facts are stored only after the user agrees, expire after `MEMORY_RETENTION_DAYS`, and "Forget me" deletes them. Export: `GET /api/memory/{device_id}` | `store.py`, `tools.py` |
| Telemetry | Voice-to-voice, STT, first token, first TTS, tool time, barge-in stop/cancel time, false barge-ins, reconnects, restored turns, session cost, returning devices | `metrics.py`, `GET /api/metrics?since=` |
| Device body | MuJoCo speaker driven live by the conversation state and the speech envelope | `sim/speaker_body.py` |
| Discovery | Evidence log + funnel that counts a person once and ignores stars, likes and followers | `discovery/` |

## Run it (macOS, Apple Silicon)

**You need:** Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), and Chrome or Brave
(for WebRTC echo cancellation).

```bash
git clone <this repo> duplex-speaker && cd duplex-speaker
uv sync --extra mac --extra dev --extra kokoro     # add --extra sim for the MuJoCo body
ollama pull qwen2.5:14b                            # calls tools reliably; qwen2.5:7b is faster but skips tools
uv run python -m speaker.get_kokoro                # Kokoro voice model files into models/ (optional)

TTS_BACKEND=kokoro OLLAMA_MODEL=qwen2.5:14b uv run speaker
```

Open **http://127.0.0.1:8765** in Chrome and click **Start speaker**. The first start downloads the Whisper model
(about 1.6 GB). A healthy start logs `stt warm`, `tts warm`, `llm warm` and no "Silero VAD unavailable".

Things to try: ask for a long story and talk over it; ask "Summarize my past sessions" and say "never mind, what time
is it?" while the ring is orange; click **Simulate network drop (5 s)** mid-reply; say "Set a timer for 20 seconds"
and drop the network. Use headphones first, then try the laptop speakers to see how echo cancellation copes.

Optional MuJoCo body (second terminal; `mjpython` is needed on macOS):

```bash
uv run --extra sim mjpython -m sim.speaker_body      # --headless prints state instead of opening a window
```

### Share it with testers (invite-only)

Invited people anywhere can use the speaker running on your Mac through an HTTPS tunnel, with personal invite codes
(`AUTH_REQUIRED=1`) that count each person once and show who came back. Setup, daily commands, invites and
troubleshooting: [docs/SHARING.md](docs/SHARING.md).

### Settings

Every setting is in `speaker/config.py` and can be overridden with an environment variable of the same name.

| Variable | Default | Notes |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` | `qwen2.5:14b` recommended (see results) |
| `TTS_BACKEND` | `say` | `kokoro` (falls back to `say` with a log line if it cannot load), `fake` for tests |
| `STT_BACKEND` | `mlx` | `faster` (faster-whisper, Linux / Raspberry Pi: `--extra whisper`), `fake` |
| `LLM_BACKEND` | `ollama` | `openai` with `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` (any OpenAI-compatible server) |
| `VAD_BACKEND` | `silero` | `energy` for the loudness-only detector |
| `END_OF_SPEECH_MS` | 650 | silence that ends a turn |
| `BARGE_IN_MS` | 220 | voiced audio needed to interrupt the speaker |
| `SILERO_THRESHOLD` / `SILERO_THRESHOLD_SPEAKING` | 0.5 / 0.8 | lower if quiet speech is missed |
| `DATA_DIR` | `data` | SQLite database and drafted documents |
| `DEBUG_HOOKS` | 0 | test-only endpoints (`/api/debug/*`) |
| `AUTH_REQUIRED` | 0 | 1 = invite code needed for anyone not on this machine (see "Share it with testers") |
| `PUBLIC_URL` | `http://127.0.0.1:8765` | base of the invite links `speaker.invite add` prints |

Inspect what happened: `sqlite3 data/speaker.db "select message from turns order by id desc limit 12"` and
`curl -s localhost:8765/api/metrics | python -m json.tool`.

## Test and measure it

```bash
uv run --extra dev pytest -q                        # 22 tests with stand-in models
uv run python -m bench.bench --mode fake            # the 5 scenarios with stand-in models (logic only, any machine)
```

Real models (record the spoken prompts once, then run against a server; a separate `DATA_DIR` keeps bench
devices out of your own database):

```bash
uv run python -m bench.make_audio                   # bench/audio/*.wav via macOS say
DATA_DIR=bench/results/real-data TTS_BACKEND=kokoro OLLAMA_MODEL=qwen2.5:14b uv run speaker   # terminal 1
uv run python -m bench.bench --mode real            # terminal 2; --only latency barge_in for a subset
```

Each run writes `bench/results/<time>-<mode>.md` and `.json`. The five scenarios: `latency`, `barge_in`,
`tool_interrupt` (passes only if the server confirms the tool was still running or held), `network_drop`,
`job_survives` (passes only on the job's own "... is done." announcement). The bench speaks the same protocol
as the browser but feeds audio straight into the socket, so it does not test the acoustic echo path.

Manual acceptance tests in the browser (real mic, speakers, Wi-Fi, room noise), guided step by step, with the
evidence read from the database after each test:

```bash
uv run python -m bench.manual_check                 # M1 to M8; --only M2 M8 for a subset
```

| # | Test | Result |
|---|---|---|
| M1 | Listens while it speaks (headphones) | pass (`bench/results/20261201-104840-manual.md`) |
| M2 to M8 | Echo without headphones, tool interruption by voice, simulated and real network drops, background job offline, memory consent, room noise | [not measured yet] |

## What still fails (honest list)

- **The start of a spoken interruption can be lost.** While the speaker talks, speech detection is stricter so its
  own echo does not interrupt it, so the user is detected late and the 300 ms of audio kept from before detection
  does not reach back far enough. In M1, "Stop, what time is it?" was transcribed as "time is it". A one-word
  "Stop" may not reach Whisper at all. Seen once (n=1). Reproduce: `uv run python -m bench.manual_check --only M1`
  and compare what you said with the transcript it shows.
- **Echo on laptop speakers** can still cause a false barge-in. Barge-in relies on Chrome's echo canceller plus the
  stricter thresholds; a false barge-in is measured (`false_barge_ins`) and the reply resumes, but it is not solved.
  Reproduce: no headphones, speakers loud, ask for a long story (manual test M2).
- **qwen2.5:7b does not reliably call tools.** It never called `set_timer` in 6 runs (it says "Starting a timer for 3
  seconds." with no timer) and, right after an interrupted reply, called `get_time` 3 of 7 times. qwen2.5:14b called
  both every time in the same runs (`get_time` 5 of 5, `set_timer` 3 of 3) but its first token is slower (p50 296.5 ms
  vs 160.9 ms). Reproduce: `OLLAMA_MODEL=qwen2.5:7b`, `bench --mode real --only barge_in job_survives`, read `turns`.
- **qwen2.5:14b sometimes answers the time without its clock tool.** Seen while recording the demo on 2 Dec
  (qwen2.5:14b + Kokoro, real microphone): after an interruption, "What is the time now?" got only "Let me check the
  time for you." with no `get_time` call (n=1); and right after a cancelled `summarize_past_sessions`, "Never mind,
  what is the time now?" got an invented "15:30" at 14:42 with no `get_time` call (n=1). The same interruption also
  lost its start: "Stop" came through as "No." Reproduce: ask for a long story, interrupt it, ask the time; then
  say "Summarize my past sessions", interrupt while the ring is amber with "Never mind, what time is it?", and
  check `turns` for a `get_time` call.
- **A very fast tool can finish before the interruption is detected.** With 7b, `summarize_past_sessions` took 266.9
  and 265.2 ms in 2 of 3 runs, finished before speech was confirmed (160 ms of voiced audio), and the interrupt landed while
  the reply was being written: the summary was never spoken, but history keeps the result instead of `CANCELLED`.
  Reproduce: `OLLAMA_MODEL=qwen2.5:7b`, `bench --mode real --only tool_interrupt`, read `interrupted_during_tool`.
- **The first request after start is slow.** In M1 the first reply took 8304.9 ms server-side (LLM first token
  5289.8 ms with qwen2.5:14b); the next turn's first token took 508.9 ms. The bench shows the same on its first
  question (7733 ms client-side in the headline run).
- **End-of-speech is a fixed 650 ms silence.** No semantic end-of-turn detection; shorter feels faster but cuts people
  off (not measured).
- **TTS first sentence is still slow** (Kokoro p50 983.8 ms) and grows with sentence length. Speaking the first
  clause of a long sentence early is not done yet.
- **STT is not streaming**: mlx-whisper runs once per utterance, so long questions add latency.
- **Transport is WebSocket, not WebRTC**: fine on a LAN, not tuned for lossy mobile networks.
- **Not dedicated hardware**: the device is a browser tab plus a MuJoCo body. An ESP32 or Raspberry Pi client would
  speak the same `/ws/device` protocol (`bench/client.py` is a reference client).

Problems found and fixed while measuring are listed at the end of [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

## Layout

```
speaker/    server, session (turns, barge-in, resume), VAD, STT/LLM/TTS backends, tools, store, metrics
web/        the browser speaker (LED ring, echo-cancelled mic worklet, playback, reconnect)
sim/        MuJoCo speaker body
bench/      simulated device client, the 5 scenarios, manual test guide, results
discovery/  evidence log, funnel, plan for finding the first users
tests/      pytest with stand-in models
docs/       documentation (below)
```

## Docs

| File | What it covers |
|---|---|
| [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) | Every bench and manual run: method, result files, numbers, and problems fixed while measuring |
| [docs/SHARING.md](docs/SHARING.md) | Running it for invited testers anywhere through a Cloudflare tunnel, with invite codes |
| [docs/DEMO_VIDEO.md](docs/DEMO_VIDEO.md) | Recording script for the demo video, with the source of every on-screen number |
| [discovery/PLAN.md](discovery/PLAN.md) | Plan for finding the first 100 users, then 10,000 |
| [bench/results/](bench/results/) | Raw result of every run (`*-real` real models, `*-fake` stand-in models, logic only; `*-manual` manual tests) |

Third-party models and libraries keep their own licenses: Whisper (via mlx-whisper), Qwen2.5 (via Ollama),
Kokoro-82M (via kokoro-onnx), Silero VAD (via pysilero-vad), MuJoCo.

All code here was written for this project. It does not include code from any employer.
