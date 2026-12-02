# Sharing the speaker with testers

This guide runs the speaker on your Mac and lets invited people anywhere use it from their own browser.
Their voice goes to your Mac over an HTTPS tunnel; your Mac does all the speech recognition, thinking and speech.

```
 tester's Chrome ──https/wss──▶ Cloudflare ──tunnel──▶ cloudflared on your Mac ──▶ http://127.0.0.1:8765 (speaker)
```

Browsers only allow the microphone on `https://` pages (or `localhost`), which is why a tunnel is needed.
Access is controlled by the speaker itself with personal invite codes (`AUTH_REQUIRED=1`).

## One-time setup

You need a domain on Cloudflare (free plan is fine).

```bash
brew install cloudflared
cloudflared tunnel login                           # browser opens: pick your domain
cloudflared tunnel create duplex-speaker           # writes ~/.cloudflared/<tunnel-id>.json (keep it secret)
cloudflared tunnel route dns duplex-speaker <sub>  # e.g. "speaker" -> speaker.<your-domain>
```

Create `~/.cloudflared/config.yml` (replace the id and hostname):

```yaml
tunnel: <tunnel-id>
credentials-file: /Users/<you>/.cloudflared/<tunnel-id>.json

ingress:
  - hostname: <sub>.<your-domain>
    service: http://127.0.0.1:8765
  - service: http_status:404
```

WebSockets need no extra setting; Cloudflare passes them through.

## Every time you share it

**Before you start:** quit Docker Desktop (it runs a Linux VM in the background) and close heavy apps (System Settings → Storage scanning the disk). They slow speech
recognition and the voice noticeably. Plug the Mac into power.

Terminal 1, the speaker (invite-only, testers' data kept apart from your own tests, Mac kept awake):

```bash
cd ~/personal/duplex-speaker
caffeinate -dims env AUTH_REQUIRED=1 DATA_DIR=data/testers TTS_BACKEND=kokoro OLLAMA_MODEL=qwen2.5:14b uv run speaker
```

Wait for `llm warm in ...`. Then ask it one question yourself at http://127.0.0.1:8765: the first request after a
start is slow (a first reply took 8304.9 ms server-side in manual test M1), the next ones are not.

Terminal 2, the public link:

```bash
cloudflared tunnel run duplex-speaker
```

It is live when `Registered tunnel connection` has appeared (4 times).

**Always include `AUTH_REQUIRED=1`.** Without it, anyone who finds the address can use your Mac.

**To stop:** Ctrl+C in both terminals. The address goes offline at once.

## Inviting people

Terminal 3 (use the same `DATA_DIR` as the server):

```bash
cd ~/personal/duplex-speaker
export DATA_DIR=data/testers PUBLIC_URL=https://<sub>.<your-domain>
uv run python -m speaker.invite add "Minji Kim"      # prints the personal link to send
uv run python -m speaker.invite list                 # who came, devices, visits, days active, first/last visit
uv run python -m speaker.invite revoke <code>        # locks that person out; an open session is cut within 10 s
```

- One invite per person. Do not share one link between people: `invite list` counts people by invite.
- The link logs the person in for 30 days (`INVITE_COOKIE_DAYS`). Without it they see a "paste your invite code" page.
- Requests made directly on your Mac (`127.0.0.1`), the bench and the MuJoCo body are never asked for a code.

### Message to send a tester

> Hi! Here is your personal link to try my voice speaker prototype: `<link>`
> Open it in **Chrome** on a laptop, click **Start speaker** and allow the microphone. Please speak **English**.
> Headphones work best. Things to try: ask a question; ask for a long story and interrupt it; ask
> "summarize my past sessions" and change your mind while it works; set a 10-second timer.
> It runs on one laptop, so please use it in our slot: `<time>`. Only the text of the conversation is stored,
> not your voice. Tell me what felt wrong; that is the most useful part.

## What you can measure from tester sessions

```bash
export DATA_DIR=data/testers
uv run python -m speaker.invite list                                   # people and returning people
curl -s "localhost:8765/api/metrics" | python -m json.tool             # latency p50/p95, barge-ins, reconnects
sqlite3 data/testers/speaker.db "select name, round(value), extra from metrics order by id desc limit 40"
```

Voice-to-voice in `/api/metrics` is server-side (end of speech detected → first audio sent) and does not include
the network to the tester or the 650 ms end-of-speech wait. Report it that way.

Log every person who tried it (and what they said about the problem) in `discovery/evidence.csv`.

## Limits

- **One conversation at a time works well.** One Mac runs one LLM, one Whisper and one voice. With several people
  talking at once, replies queue and slow down (how much is [not measured yet]). Use time slots.
- **Distance adds delay.** Every reply also travels between the tester and your Mac. It is [not measured yet] for
  testers abroad; their sessions in `data/testers` are where that number will come from.
- **English only** for now: Whisper is set to English and the Kokoro voice is English.
- **Privacy:** the page tells testers that conversation text (not audio) is stored on your computer. Keep
  `data/testers/` private; it is ignored by git.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Tester sees "This site can't be reached" or a Cloudflare 1033 error | Terminal 2 (`cloudflared tunnel run`) is not running |
| Tester sees a Cloudflare 502 | Terminal 1 (the speaker) is not running or still starting |
| "Enter your invite code" after opening the link | The code was revoked or mistyped; `invite list` to check, `invite add` for a new one |
| Page loads but the mic does not start | Not Chrome/Brave, or mic permission denied (click the lock icon in the address bar) |
| Replies are very slow | Something else is using the Mac (Docker Desktop, Storage scan); or several testers at once |
| Ring keeps interrupting itself on laptop speakers | Echo; ask the tester to use headphones |

## Remove everything

```bash
cloudflared tunnel delete duplex-speaker     # stop it first
rm ~/.cloudflared/config.yml
```

Then delete the `<sub>` CNAME record in the Cloudflare dashboard (your domain → DNS).
