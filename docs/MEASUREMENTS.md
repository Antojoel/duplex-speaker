# Measurement log

Every number here comes from a result file in `bench/results/` (or, where stated, from the SQLite database the
server wrote during that run). Nothing is rounded or estimated; anything not measured says [not measured yet].
Entries are in the order they were run (30 Nov to 1 Dec 2026), on one MacBook Pro (Apple Silicon), so later entries
reflect code changes described in each entry. The README shows the current headline numbers.

Two voice-to-voice numbers appear throughout. They are not the same thing:

- **client-side**: from the last mic frame of the question to the first reply audio, measured by the bench device.
  It **includes** the end-of-speech wait (`END_OF_SPEECH_MS`).
- **server-side**: from the moment the server decided the user stopped talking to the first audio sent.
  It **excludes** that wait.

The bench feeds recorded WAV prompts straight into the socket, so it does not test the acoustic echo path.
Fake-mode numbers test the logic with stand-in models and are not model latency.

## 1. Fake mode (logic only)

(`bench/results/20261130-153618-fake.md`; stand-in models with fixed delays, so this checks the logic, not model speed):

| Scenario | Result |
|---|---|
| Barge-in: talk over a reply → audio stopped | 214 ms (220 ms of speech needed to count as an interruption) |
| Interrupt during a tool call → stopped | 1899 ms; new request answered. Speech during a tool call only cancels after the utterance ends and is transcribed as real words (noise fix), so this includes the 1.2 s test utterance + 650 ms end-of-speech wait. (An older run, before that fix, gave 115 ms.) |
| Network drop 3 s → restored | socket open → restored 16 ms; 4 turns of history restored; first sentence after reconnect "Sorry, I lost the connection. As I was saying," |
| Background timer while offline | announced after reconnect (8260 ms after reconnect) |
| Voice-to-voice (client-side, includes the 650 ms end-of-speech wait) | 1137, 1128, 1131 ms; median 1131 ms |

## 2. First real run: qwen2.5:7b, `say`

(`bench/results/20261130-153907-real.md`, 30 Nov 2026; mlx-whisper large-v3-turbo, Ollama qwen2.5:7b, macOS `say`, Silero VAD active).
The bench feeds recorded WAVs straight into the socket, so the acoustic echo path is **not** tested here.

| Scenario | Result (from the result file) |
|---|---|
| Voice-to-voice, **client-side** (last mic frame of the question → first reply audio; **includes the 650 ms end-of-speech wait**) | 5585, 3860, 3313 ms; median 3860 ms (n=3) |
| Barge-in: talk over a reply → audio stopped | 372 ms; new request answered; history marks `[interrupted by the user]` |
| Interrupt during a tool call | `summarize_past_sessions`, talk-over → stop 2729 ms, new request answered. **But no tool was actually interrupted**: the tool had already crashed (see "What still fails" in the README), the interrupt hit the spoken error reply (`during_tool: false`) |
| Network drop 3 s → restored | socket open → restored 12 ms; 3 history turns restored; 1 sentence heard before the drop; first sentence after reconnect "Once upon a time, in a small coastal village, there lived a man named Thomas." (the turn was still generating, so the unheard sentences were flushed without the "As I was saying" prefix) |
| Background timer while offline | **skipped**: "the model did not start a background job" (it replied "Starting a timer for 3 seconds." without calling `set_timer`) |

Voice-to-voice, **server-side** (end of speech detected → first audio sent; **excludes** the end-of-speech wait).
The "Server-side metrics" block inside the result file comes from `/api/metrics`, which sums over the whole
`data/speaker.db` including earlier manual sessions (it says p50 4337.6 ms, p95 13064.8 ms, n=37), so it is not this run.
Scoped to this run's rows only (metrics ids 275–333 in `data/speaker.db`, same percentile method as `speaker/metrics.py`):

| Metric (this run only) | p50 | p95 | n |
|---|---|---|---|
| Voice-to-voice, server-side | 2950.2 ms | 4523.7 ms | 10 |
| STT (mlx-whisper) | 659.4 ms | 1126.0 ms | 10 |
| LLM first token (qwen2.5:7b) | 179.4 ms | 1590.4 ms | 10 |
| TTS first sentence (`say`) | 1506.1 ms | 1610.6 ms | 10 |

## 3. Real run after the first fixes

(`bench/results/20261130-170548-real.md`: null tool args fixed, stricter tool
rules in the prompt, `tool_interrupt` now checks `during_tool`, server-side block scoped to the run,
`DATA_DIR=bench/results/real-data`). From the result file:

| Scenario | Result |
|---|---|
| Voice-to-voice, **client-side** (includes the end-of-speech wait) | 6059, 3186, 3038 ms; median 3186 ms (n=3) |
| Barge-in → audio stopped | 359 ms |
| Interrupt during a tool call | `summarize_past_sessions` ran (509.9 ms) and returned a summary; talk-over → stop 2699 ms; `interrupted_during_tool: false` (see "What still fails" in the README) |
| Network drop 3 s → restored | socket open → restored 16 ms; 4 history turns restored; first sentence after reconnect "Sorry, I lost the connection. As I was saying," |
| Background timer while offline | **skipped**: "the model did not start a background job" |

- Voice-to-voice (server, end of speech detected -> first audio sent; excludes the end-of-speech wait): p50 2662.7 ms, p95 4591.8 ms (n=11)
- STT: p50 601.4 ms, p95 969.0 ms (n=11)
- LLM first token: p50 167.7 ms, p95 1374.7 ms (n=11)
- TTS first sentence: p50 1417.5 ms, p95 1531.0 ms (n=12)

## 4. Before/after: `END_OF_SPEECH_MS` 650 → 450

One variable changed, nothing else. 5 alternating rounds
(450, 650, 450, 650, ...), server restarted for every run, same command `--only latency barge_in`, each setting with its
own `DATA_DIR` (`bench/results/real-data-eos450`, `-eos650`). Client-side values are pooled from the result files;
p50/p95 are `numpy.percentile`. Server-side values are every row in that setting's database (n is larger because the
barge-in scenario's turns are included, so do not subtract one from the other).

| | 650 ms (before) | 450 ms (after) |
|---|---|---|
| Result files | `20261130-181245`, `-181410`, `-181541`, `-181710`, `-181837` (`-real.md`) | `20261130-181156`, `-181327`, `-181455`, `-181627`, `-181753` (`-real.md`) |
| Voice-to-voice, **client-side** (includes the wait) | p50 2954.0 ms, p95 3116.5 ms (n=15) | p50 2835.0 ms, p95 3852.3 ms (n=15) |
| Voice-to-voice, **server-side** (excludes the wait) | p50 2451.8 ms, p95 2664.0 ms (n=25) | p50 2317.1 ms, p95 2781.3 ms (n=25) |
| Barge-in → audio stopped | p50 374.0 ms, p95 382.0 ms (n=5) | p50 367.0 ms, p95 377.2 ms (n=5) |

Reading it honestly: client-side p50 is 119 ms lower with 450 ms, less than the 200 ms that was removed, and the
server-side part (which the wait does not touch) also moved by 134.7 ms between the settings, so run-to-run noise is
about as large as the effect. The 450 ms p95 is higher because of one 5722 ms value (first question of the first run;
it is kept, not dropped). Each recorded prompt ends with 200–260 ms below -42 dBFS, so part of the wait is already
inside the client-side number. The tradeoff, people cut off mid-thought, cannot show up here because the prompts have
no pauses: cut-offs at 450 ms [not measured yet]. A first attempt with n=3 per side (`20261130-154138-real.md` vs
`20261130-154045-real.md`) showed a 333 ms p50 drop; the n=15 run above supersedes it. The largest fixed cost is still
`say`: TTS first sentence p50 1348.5 ms (650 ms setting, n=25), against 165.5 ms for the LLM's first token.

## 5. Interrupt mid tool call fixed; 7b vs 14b, one run each

(same code, full real bench, fresh server and
`DATA_DIR` for each model). The fix: when the user starts talking during a tool call and the tool finishes first, its
result is held, not used, until the utterance is transcribed; words cancel it (`CANCELLED` in history), noise lets the
turn continue (`session.py: _hold_tool_result`, tests `test_words_after_a_fast_tool_finished_still_cancel_it`,
`test_noise_while_tool_result_is_held_keeps_the_result`). `job_survives` now only passes on the job's own
"... is done." sentence (it had matched a replayed "I have set the timer" sentence once, see "Fixed while measuring").

| From the result file | qwen2.5:7b (`20261130-191342-real.md`) | qwen2.5:14b (`20261130-191546-real.md`) |
|---|---|---|
| Voice-to-voice, **client-side** (includes the 650 ms wait) | 5622, 3023, 2830 ms; median 3023 ms | 8340, 3724, 3806 ms; median 3806 ms |
| Voice-to-voice, **server-side** (excludes the wait) | p50 2402.0 ms, p95 12596.3 ms (n=10) | p50 3041.0 ms, p95 6287.8 ms (n=9) |
| LLM first token | p50 166.3 ms, p95 9515.1 ms (n=10) | p50 294.3 ms, p95 2766.3 ms (n=11) |
| Barge-in → audio stopped | 372 ms | 377 ms |
| Interrupt during a tool call | `interrupted_during_tool: true`, tool done in 693.8 ms, talk-over → stop 2673 ms, `CANCELLED` in history, next question answered with `get_time` | `interrupted_during_tool: true`, tool done in 1493.4 ms, talk-over → stop 2646 ms, `CANCELLED` in history, next question answered with `get_time` |
| Network drop 3 s | restored 17 ms, 4 turns, "Sorry, I lost the connection. As I was saying," | restored 15 ms, 4 turns, "Sorry, I lost the connection. As I was saying," |
| Background timer while offline | **skipped** (no `set_timer` call; said "Starting a timer for 3 seconds.") | called `set_timer`; strict re-run `20261130-191642-real.md`: "Your timer timer for 3 seconds is done." 9368 ms after reconnect |
| "Stop. What time is it?" during the story (from `turns`) | no tool call, "[get_time] It's 11:45 PM." at 19:12 | no tool call, "Let me check the time for you." and nothing else |

So with this prompt, 14b calls `set_timer` and 7b does not, at a cost of 128.0 ms more LLM first token at p50
(n=1 run per model; not enough to choose a model on).

## 6. Interruption marker; 7b vs 14b, 5 runs each

(30 Nov, late). Change: the stored history still ends an
interrupted reply with `[interrupted by the user]`, but the model no longer sees that bracketed text; it sees its reply
without markers and the user's next message starts with "(I interrupted you.)" (`session.py: model_view`, test
`test_model_view_hides_bracket_markers_and_flags_the_interruption`). Then, per model, 3 full real runs and 2
`--only barge_in` runs, fresh server each, own `DATA_DIR` (`bench/results/real-data-marker-7b`, `-14b`). Counts are
read from those databases; latency p50/p95 with `numpy.percentile` (client: the 3 full runs' latency values; server:
every row in the database). The 7b batch started while the Kokoro code was being added to `tts.py`/`config.py`/
`server.py`; for `TTS_BACKEND=say` that code only adds a no-op `warmup()`.

| | qwen2.5:7b | qwen2.5:14b |
|---|---|---|
| Result files | `20261130-214436`, `-214644`, `-214916`, `-214941`, `-215000` | `20261130-215229`, `-215448`, `-215651`, `-215719`, `-215746` |
| `get_time` called, question right after an interrupted reply | 3 of 7 | 5 of 5 |
| `get_time` called, question right after a cancelled tool | 1 of 1 | 2 of 2 |
| `set_timer` called | 0 of 3 | 3 of 3 |
| Background timer while offline (`job_survives`) | skipped 3 of 3 | announced 3 of 3 (7758, 7680, 9387 ms after reconnect) |
| Interrupt during a tool call (`interrupted_during_tool`) | true 1 of 3 (see "What still fails" in the README) | true 2 of 2; 1 run skipped (no tool call) |
| Network drop 3 s | restored 3 of 3 (13, 16, 12 ms) | restored 3 of 3 (16, 16, 16 ms) |
| Voice-to-voice, **client-side** (includes the 650 ms wait) | p50 3102.0 ms, p95 4849.2 ms (n=9) | p50 3949.0 ms, p95 7514.6 ms (n=9) |
| Voice-to-voice, **server-side** (excludes the wait) | p50 2300.7 ms, p95 3793.8 ms (n=35) | p50 2944.9 ms, p95 4022.2 ms (n=31) |
| LLM first token | p50 160.9 ms, p95 250.3 ms (n=39) | p50 296.5 ms, p95 541.5 ms (n=41) |
| TTS first sentence (`say`) | p50 1373.0 ms, p95 1510.5 ms (n=36) | p50 1354.7 ms, p95 1630.5 ms (n=43) |
| Barge-in → audio stopped | 371, 399, 375, 365, 367 ms | 370, 362, 379, 367, 363 ms |

Before the marker change, `get_time` after an interrupted reply was 2 of 14 (both models, same prompt). After: 7b 3 of
7, 14b 5 of 5. 14b is the model that uses tools reliably here; it costs 847.0 ms more client-side at p50.

## 7. Before/after: `TTS_BACKEND` say → kokoro

(1 Dec; Kokoro-82M via `kokoro-onnx`, voice `af_heart`, in-process, run
in a worker thread). One variable changed. qwen2.5:14b, `END_OF_SPEECH_MS` 650, 5 alternating rounds (say, kokoro, ...),
server restarted for every run, same command `--only latency barge_in`, own `DATA_DIR` per setting
(`bench/results/real-data-tts-say`, `-tts-kokoro`; the startup log confirmed the backend in every run, no fallback).
Client-side values pooled from the result files; server-side from every row in that setting's database.

| | `say` (before) | Kokoro (after) |
|---|---|---|
| Result files | `20261201-090225`, `-090417`, `-090609`, `-090801`, `-091000` | `20261201-090322`, `-090514`, `-090705`, `-090900`, `-091103` |
| TTS first sentence | p50 1435.9 ms, p95 1683.4 ms (n=25) | p50 983.8 ms, p95 1546.7 ms (n=25) |
| Voice-to-voice, **server-side** (excludes the wait) | p50 3311.9 ms, p95 4437.4 ms (n=25) | p50 2568.4 ms, p95 3806.8 ms (n=25) |
| Voice-to-voice, **client-side** (includes the 650 ms wait) | p50 4154.0 ms, p95 7292.1 ms (n=15) | p50 3655.0 ms, p95 4345.0 ms (n=15) |
| LLM first token (unchanged part) | p50 302.2 ms (n=30) | p50 298.4 ms (n=30) |
| STT (unchanged part) | p50 573.7 ms (n=25) | p50 563.9 ms (n=25) |
| Barge-in → audio stopped | 372, 379, 371, 362, 377 ms | 379, 379, 372, 379, 383 ms |

TTS first sentence p50 is 452.1 ms lower, server-side voice-to-voice p50 743.5 ms lower, client-side p50 499 ms lower;
the parts that did not change (STT, LLM first token) stayed within 10 ms. The `say` p95 includes one 13002 ms value
(first question of the first run; kept). Tradeoff: Kokoro's time grows with sentence length (467 ms for a 1.71 s
sentence, 1069 ms for a 4.78 s one in a direct test), so a long first sentence is still slow (p95 1546.7 ms);
`say` costs about the same for any sentence. Kokoro adds two model files (325,532,387 + 28,214,398 bytes) and 10 packages. Voice quality
judged by ear: [not measured yet].

## 8. Headline run: qwen2.5:14b + Kokoro, all five scenarios

`bench/results/20261201-113141-real.md` (1 Dec; `TTS_BACKEND=kokoro OLLAMA_MODEL=qwen2.5:14b`, `END_OF_SPEECH_MS` 650,
server on port 8766 with `DATA_DIR=bench/results/real-data-headline`; startup log: `tts=kokoro`, no fallback, no
"Silero VAD unavailable"). From the result file:

| Scenario | Result |
|---|---|
| Voice-to-voice, **client-side** (includes the 650 ms wait) | 7733, 3633, 4284 ms; median 4284 ms (n=3) |
| Barge-in: talk over a reply → audio stopped | 379 ms; new request answered; history marks `[interrupted by the user]` |
| Interrupt during a tool call | `summarize_past_sessions`, `interrupted_during_tool: true`, tool done in 1683.7 ms, talk-over → stop 3494 ms, new request answered |
| Network drop 3 s → restored | socket open → restored 15 ms; 4 history turns restored; first sentence after reconnect "Sorry, I lost the connection. As I was saying," |
| Background timer while offline | announced after reconnect: "Your timer timer for 3 seconds is done." 6265 ms after reconnect |

- Voice-to-voice (server, end of speech detected -> first audio sent; excludes the end-of-speech wait): p50 2559.7 ms, p95 5939.3 ms (n=9)
- STT: p50 563.6 ms, p95 1360.0 ms (n=11)
- LLM first token: p50 401.9 ms, p95 2700.0 ms (n=12)
- TTS first sentence: p50 717.4 ms, p95 1344.2 ms (n=13)
- Barge-ins: 2 (1 during a tool call), false barge-ins: 0
- Errors: 0

The first question of the run is slow (7733 ms client-side): the first request to a freshly loaded 14b model.

## 9. Manual acceptance tests in the browser (M1 to M8)

Guided by `uv run python -m bench.manual_check`, done by the owner with a real microphone, qwen2.5:14b + Kokoro.

| # | Test | Verdict | Evidence |
|---|---|---|---|
| M1 | Listens while it speaks (headphones on) | pass | `bench/results/20261201-104840-manual.md`: 1 barge-in, stop sent 0.3 ms after speech was detected, history marks the interruption, `get_time` called, 0 errors |
| M2 to M8 | echo without headphones, tool interruption, simulated and real network drops, background job offline, memory consent, room noise | [not measured yet] | |

Seen in M1 and not visible in the bench: the interruption "Stop, what time is it?" was transcribed as "time is it"
(the start was lost), and the first reply took 8304.9 ms server-side because the LLM's first token took 5289.8 ms
(first request after start; the next turn's first token took 508.9 ms). Both are in the README's "What still fails".

## Fixed while measuring

- **Fixed on 30 Nov: interruption mid tool call was a race the real bench always lost.** Speech during a tool only
  cancels after the utterance ends and Whisper finds words, so a tool that finished first (509.9 ms in
  `20261130-170548-real.md`) was used and spoken anyway, and `interrupted_during_tool` was `false`. Now the finished
  result is held until that is decided (see "Measure it"); `true` for both models in the runs above.
- **Fixed on 30 Nov: `job_survives` could pass without the job being announced.** It matched any sentence with
  "timer" after reconnect, so in `20261130-191546-real.md` it matched the replayed "I have set the timer for 3
  seconds." and closed the socket; the job stayed `delivered=0`. It now waits for the job's "... is done." sentence.
- Fixed on 2 Dec: after **New session** (or a server restart) the browser dropped every reply as late audio. The
  new session numbers its turns from 1 again, but the page kept the old session's higher turn number. The page now
  resets its turn tracking when a different session is restored (`web/app.js`, `restored` handler).
- Fixed on 1 Dec: `set_timer`'s default label was "timer", so the announcement read "Your timer timer for 3 seconds
  is done." (as quoted in the 30 Nov results above). It now reads "Your timer for 3 seconds is done."
- Fixed on 30 Nov: `summarize_past_sessions` crashed when the model passed `{"limit": null}` (`int(None)`); null
  optional tool args are now dropped so defaults apply (`session.py: _run_tool`, test
  `test_tool_call_with_null_optional_args_uses_defaults`). `/api/metrics` summed the whole database, so bench
  "server-side" numbers mixed in older sessions; it now takes `?since=` and the bench passes its start time. Real-bench
  runs from now on use `DATA_DIR=bench/results/real-data` so bench devices stay out of `data/speaker.db`.
