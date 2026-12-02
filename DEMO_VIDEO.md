# Demo video: recording script

Target: **2.5 to 3 minutes**, one take per scene, cut together. It shows the four things MUST defines as done
(keeps listening while it speaks, handles an interruption mid tool call, restores context after a network drop,
the same users come back), one before/after, and one honest failure.

Rule for the whole video: **every number on screen comes from a file in `bench/results/`** (sources listed in
scene 7). Do not show a number you did not measure. Live latency will differ from the overlays; that is fine,
the overlays say where their numbers come from.

---

## Before you record (15 minutes)

**Mac**
- [ ] Plugged in. Quit Docker Desktop (it runs a Linux VM in the background), close System Settings (Storage scans the disk) and anything heavy: they slow the replies.
- [ ] Do Not Disturb on. Hide the Dock and desktop clutter. Close unrelated browser tabs.
- [ ] Browser zoom so the LED ring and the Conversation log are both readable (about 125%).

**Speaker** (a clean data folder so the "Measured" panel shows only the demo):

```bash
cd ~/personal/duplex-speaker
caffeinate -dims env DATA_DIR=data/demo TTS_BACKEND=kokoro OLLAMA_MODEL=qwen2.5:14b uv run speaker
```

- [ ] Wait for `llm warm in ...`. Open http://127.0.0.1:8765, click **Start speaker**, allow the mic.
- [ ] **Warm-up, not recorded:** ask "What is the capital of France?" and "How far away is the moon?". The first
      request after a start is slow (8304.9 ms in manual test M1); this also creates the earlier session that
      scene 4 summarizes. Then click **New session**.
- [ ] Optional: MuJoCo body in a second window: `uv run --extra sim mjpython -m sim.speaker_body`.

**Headphones or speakers?**
- Laptop speakers prove echo handling (much stronger evidence), but echo on speakers can still cause a false
  barge-in (see "What still fails"). Do one rehearsal of scene 3 on speakers. If it interrupts itself, use
  headphones and capture the computer's audio in OBS so viewers still hear the replies.

**Recording**
- **Option A (recommended): OBS Studio.** Scene = "macOS Screen Capture" of the browser window (tick *Capture
  audio*, so the speaker's voice is recorded cleanly) + "Audio Input Capture" of your mic + optional webcam
  in a corner. Record 1920×1080, 30 fps, MP4.
- **Option B: phone on a stand filming the laptop** with speakers on. Less polished, more obviously real.
  Good as a 10 s cutaway even if you use OBS for the rest.
- Do a 10 s test recording and listen to it: both voices audible, your voice not louder than the speaker's.

**How to talk to it**
- Speak clearly, at normal speed. Pause briefly before you interrupt, then say the whole sentence: the first word
  of an interruption can be lost (known failure, scene 7), so do not rely on a one-word "Stop".
- If a take goes wrong, keep the recording running, click **New session**, and redo the scene. Cut it later.

---

## Scene 1: Hook (0:00 to 0:10)

**Screen:** title card over the speaker page: *"A voice speaker you can interrupt, even mid task."*
Small text: *"Runs on one MacBook. Every number measured."*

**Voice-over:** "This is a voice speaker that keeps listening while it talks. You can cut it off mid sentence,
or mid task, pull the network, and it carries on where it left off. Let me show you."

## Scene 2: Normal conversation (0:10 to 0:30)

**Screen:** the page; ring grey, label `idle`.

**You say:** "What is the capital of France?"

**Expect:** ring blue `listening` while you talk → purple `thinking` → green `speaking`: "The capital of France
is Paris." Your words and its reply appear in the Conversation log.

**Voice-over (over the reply):** "Chrome is the device: it streams the microphone with echo cancellation. My Mac
does the rest locally: Whisper for speech, Qwen for the reasoning, Kokoro for the voice. No cloud APIs."

**If it goes wrong:** a slow first reply means the warm-up was skipped. Ask again.

## Scene 3: It keeps listening while it speaks (0:30 to 0:55)

**You say:** "Tell me a long story about a lighthouse keeper."

**Expect:** green `speaking`, the story starts.

**After 2 sentences, you say:** (brief pause) "Stop, what time is it?"

**Expect:** the audio stops almost immediately; ring orange `interrupted` then blue; the log shows `interrupted`;
it answers with the real time (it calls its clock tool).

**Voice-over:** "It never stops listening. The moment it hears a real voice over its own, it stops talking, and
it remembers only what I actually heard. That matters: the next answer is based on what I heard, not on
what it planned to say."

**Overlay (bottom third):** *"Talk over a reply → audio stopped: 379 ms (bench, 20261201-113141-real.md)"*

**If it goes wrong:** if it did not stop, you spoke too softly or too briefly: say the whole sentence louder. If it
stopped by itself before you spoke (echo), switch to headphones for this scene.

## Scene 4: Interruption in the middle of a tool call (0:55 to 1:25)

**You say:** "Summarize my past sessions."

**Expect:** purple `thinking`, then the ring turns **amber** with label `tool` (it is reading and summarizing the
warm-up session).

**As soon as the ring turns amber, you say:** "Never mind. What time is it?"

**Expect:** the summary is never spoken; it answers the time instead.

**Voice-over:** "Now I interrupt it while it is busy with a task. It first checks that I actually said words, so
a cough cannot cancel my request, then it cancels the task, records in its memory that the task was cancelled,
and answers the new question."

**Overlay:** *"Tool cancelled while running: interrupted_during_tool = true (bench, 20261201-113141-real.md)"*

**If it goes wrong:** if it speaks the summary before you finish, you started talking too late; speak the instant
the ring turns amber. The summary took 1683.7 ms in the headline bench run, so the window is short. Redo with
**New session** and try again.

## Scene 5: Network drop, context restored (1:25 to 1:55)

**You say:** "Tell me a long story about a lighthouse keeper."

**After its first sentence, click:** **Simulate network drop (5 s)**.

**Expect:** the ring turns **red** `offline`; the log shows `network drop (5 s)`. After 5 s it reconnects:
`reconnected · conversation restored`, and it continues: "Sorry, I lost the connection. As I was saying, ..."

**Then you say:** "What were we just talking about?"

**Expect:** it says the lighthouse keeper story.

**Voice-over:** "The conversation belongs to the session, not to the network connection. When the link drops,
the server keeps the reply, notes exactly which sentences I heard, and when the device comes back it picks up
from there."

**Overlay:** *"Reconnect → conversation restored: 15 ms; 4 turns restored (bench, 20261201-113141-real.md)"*

## Scene 6: A background task survives the drop (1:55 to 2:15)

**You say:** "Set a timer for 5 seconds."

**Expect:** it confirms the timer (wording varies); the log shows `background set_timer running`.

**Immediately click:** **Simulate network drop (5 s)**. The timer finishes while the device is offline.

**Expect after reconnect:** "Your timer for 5 seconds is done."

**Voice-over:** "Longer tasks run in the background and belong to the session too. This timer finished while the
device was offline, and it was still announced when the device came back."

**Overlay:** *"Timer finished offline → announced 6265 ms after reconnect (bench, 20261201-113141-real.md)"*

## Scene 7: Measured, including what fails (2:15 to 2:45)

**Screen:** the README on GitHub, scrolled to *Results at a glance* and the before/after table; then
*What still fails*. Zoom in on each table while you talk.

**Voice-over:**
"Everything you saw is measured by a bench that speaks the same protocol as the browser. One example of an
improvement: switching the voice from macOS `say` to Kokoro cut the time to the first spoken sentence from
1435.9 to 983.8 milliseconds at the median, over 25 replies each."

"And I keep a list of what still fails. For example: while it is talking, it listens more strictly so it does
not hear itself, so the first word of an interruption can get lost. In one test, 'Stop, what time is it' came
through as 'time is it'. It is written down with steps to reproduce it."

**Overlays (only these numbers):**
- *"First sentence spoken: say 1435.9 ms → Kokoro 983.8 ms (p50, n=25 each)"*
- *"Voice-to-voice, server-side: 3311.9 ms → 2568.4 ms (p50, n=25 each)"*
- *"Interruption start lost: 'Stop, what time is it?' → 'time is it' (manual test M1, n=1)"*

## Scene 8: People can try it, and come back (2:45 to 3:00)

**Screen:** terminal with `uv run python -m speaker.invite list` (blur or crop the code column), then the
GitHub repo page.

**Voice-over:** "Invited testers can try it from anywhere: my Mac serves it through a secure tunnel, and each
person gets their own invite, so I count people once and see who comes back on another day. The code, the
bench and every result are on GitHub."

**End card:** `github.com/Antojoel/duplex-speaker`, your name, and "Built by me, from scratch, for this
application."

---

## Editing checklist

- [ ] Do not trim or speed up the waits while it thinks: real reply times are part of the evidence. Only cut dead
      air before your first word and after the last reply.
- [ ] Captions on (many viewers watch muted). Burn in or upload an `.srt`.
- [ ] Overlays: white text on a dark bar, bottom third, 4 to 5 s each. Exact numbers as written above.
- [ ] **Blur invite codes** in scene 8, and any personal tabs or notifications.
- [ ] Music: none, or very low. The two voices are the content.
- [ ] Export 1080p MP4. Upload to YouTube as **Unlisted**.

## Description to paste under the video

> duplex-speaker: a full-duplex voice speaker prototype. It keeps listening while it speaks, can be interrupted
> mid sentence or mid tool call, restores context after a network drop, and runs background jobs that survive it.
> Runs locally on one MacBook (Whisper, Qwen2.5 14B via Ollama, Kokoro TTS, Silero VAD).
> The live clips are uncut: reply times, interruptions and reconnects are shown in real time.
> Code, bench and every measurement, including what still fails: https://github.com/Antojoel/duplex-speaker

Then put the video link at the top of the README.

## Number sources for the overlays

| Overlay | Source |
|---|---|
| 379 ms stop; `interrupted_during_tool = true`; 15 ms restore, 4 turns; 6265 ms timer | `bench/results/20261201-113141-real.md` |
| say 1435.9 → Kokoro 983.8 ms; 3311.9 → 2568.4 ms (n=25 each) | `docs/MEASUREMENTS.md` section 7, ten result files listed there |
| "Stop, what time is it?" → "time is it" | `bench/results/20261201-104840-manual.md` (M1) |
| 8304.9 ms cold first reply (setup note only) | manual test M1, server log of 1 Dec |
