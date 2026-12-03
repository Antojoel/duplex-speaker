"""Guided manual acceptance tests M1-M8 in the browser (results in docs/MEASUREMENTS.md), with automatic evidence from the database.

  uv run python -m bench.manual_check              # server must be running: uv run speaker
  uv run python -m bench.manual_check --only M1 M3

For each test it prints the steps, waits while you do them in the browser, then reads data/speaker.db for
everything that happened since the test started (metrics, messages, jobs, facts) and asks you pass/fail.
Results are saved after every test to bench/results/<time>-manual.md and .json, so stopping early loses nothing.
The automatic checks are evidence for your judgement, not a replacement for it: you heard what happened.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

TESTS = {
    "M1": ("Listens while it speaks (headphones ON)", [
        "Put headphones on.",
        "Say: \"Tell me a long story about a lighthouse keeper.\"",
        "After it has spoken about 2 sentences, say: \"Stop, what time is it?\"",
        "Wait for the answer, then come back here."],
        "audio stops in under ~0.5 s, the correct time is answered, history shows [interrupted by the user]"),
    "M2": ("Echo robustness (headphones OFF, laptop speakers, normal volume)", [
        "Take headphones off. Laptop speakers at normal volume.",
        "Say: \"Tell me a long story about a lighthouse keeper.\"",
        "Let it talk for ~10 seconds WITHOUT saying anything (does it interrupt itself?).",
        "Then say: \"Stop, what time is it?\" and wait for the answer."],
        "no self-interruptions while you were silent; your real interruption still works"),
    "M3": ("Interruption mid tool call", [
        "Click \"New session\" (you need at least one earlier session; M1/M2 count).",
        "Say: \"Summarize my past sessions.\"",
        "As soon as the ring turns orange (tool running), say: \"Never mind, what time is it?\"",
        "Wait for the answer."],
        "summary dropped, time answered, a CANCELLED tool message in the database"),
    "M4": ("Context after a (simulated) network drop", [
        "Say: \"Tell me a long story about a lighthouse keeper.\"",
        "While it is speaking, click \"Simulate network drop (5 s)\".",
        "Watch: ring blinks red, then it reconnects and continues (\"As I was saying...\").",
        "Then ask: \"What were we just talking about?\""],
        "red blinking ring, reconnect, 'As I was saying', correct recall"),
    "M5": ("Context after a REAL Wi-Fi drop", [
        "Say: \"Tell me a long story about a lighthouse keeper.\"",
        "While it is speaking, turn Wi-Fi OFF for about 10 seconds, then ON.",
        "(The server is on this Mac, so if the page does not notice, note that: it is a real finding.)",
        "Then ask: \"What were we just talking about?\""],
        "same as M4"),
    "M6": ("Background job while offline", [
        "Say: \"Set a timer for 20 seconds.\"",
        "Turn Wi-Fi OFF right away, keep it off for 25 seconds, then turn it ON.",
        "Wait up to ~15 seconds after reconnecting."],
        "the timer is announced after reconnect"),
    "M7": ("Memory needs consent; forget works", [
        "Make sure \"Allow long-term memory\" is UNticked.",
        "Say: \"Remember that I like filter coffee.\"  -> it should refuse / ask for consent.",
        "Tick \"Allow long-term memory\". Say again: \"Remember that I like filter coffee.\"  -> stored.",
        "Click \"New session\". Ask: \"What do you know about me?\"  -> should mention filter coffee.",
        "Click \"Forget me\" (or say \"Forget everything about me\")."],
        "refused without consent, stored with consent, recalled in a new session, gone after forget"),
    "M8": ("Noise immunity (Silero)", [
        "Do NOT speak for this test.",
        "Stay silent ~30 s with a fan / AC / normal room noise on.",
        "Then tap the desk a few times and cough twice.",
        "Watch the LED ring: it should stay calm."],
        "no turns started, noise ignored ~0, ring calm"),
}


class DB:
    def __init__(self, path):
        self.con = sqlite3.connect(path)

    def q(self, sql, args=()):
        return self.con.execute(sql, args).fetchall()

    def metrics(self, since, *names):
        marks = ",".join("?" * len(names))
        return [(n, v, json.loads(e) if e else {}) for n, v, e in
                self.q(f"select name, value, extra from metrics where ts>=? and name in ({marks}) order by id",
                       (since, *names))]

    def messages(self, since):
        return [json.loads(m) for (m,) in self.q("select message from turns where ts>=? order by id", (since,))]


def short(m):
    if m.get("tool_calls"):
        return f"{m['role']}: -> calls {', '.join(c['name'] for c in m['tool_calls'])}"
    return f"{m['role']}: {(m.get('content') or '')[:110]}"


def evidence(name, db: DB, t0: float) -> list[str]:
    msgs = db.messages(t0)
    tools = [c["name"] for m in msgs for c in (m.get("tool_calls") or [])]
    out = []
    count = lambda *n: len(db.metrics(t0, *n))
    if name in ("M1", "M2"):
        barges = db.metrics(t0, "barge_in")
        stop = [round(v, 1) for _, v, _ in db.metrics(t0, "barge_in_stop_sent_ms")]
        out += [f"barge-ins: {len(barges)} (reasons: {[e.get('reason') for _, _, e in barges]}), stop sent ms: {stop}",
                f"false barge-ins (sound without words while it talked): {count('false_barge_in')}",
                f"noise ignored: {count('ignored_noise', 'ignored_noise_while_busy')}",
                f"history marks an interruption: {any('[interrupted by the user]' in (m.get('content') or '') for m in msgs)}",
                f"get_time called: {'get_time' in tools}"]
    elif name == "M3":
        barges = db.metrics(t0, "barge_in")
        out += [f"summarize_past_sessions called: {'summarize_past_sessions' in tools}",
                f"interrupt landed during the tool: {any(e.get('during_tool') for _, _, e in barges)}",
                f"CANCELLED tool message: {any(m['role'] == 'tool' and (m.get('content') or '').startswith('CANCELLED') for m in msgs)}",
                f"result held while deciding (ms): {[round(v) for _, v, _ in db.metrics(t0, 'tool_result_held_ms')]}",
                f"get_time called: {'get_time' in tools}"]
    elif name in ("M4", "M5"):
        out += [f"reconnects: offline ms {[round(v) for _, v, _ in db.metrics(t0, 'reconnect_offline_ms')]}",
                f"context turns restored: {[int(v) for _, v, _ in db.metrics(t0, 'context_restored_turns')]}",
                f"sentences replayed: {int(sum(v for _, v, _ in db.metrics(t0, 'resumed_sentences')))}",
                f"'As I was saying' in history: {any('As I was saying' in (m.get('content') or '') for m in msgs)}"]
    elif name == "M6":
        jobs = db.q("select job_id, kind, status, delivered, result from jobs where created>=?", (t0,))
        out += [f"set_timer called: {'set_timer' in tools}",
                f"jobs: {jobs or 'none'}",
                f"reconnects: offline ms {[round(v) for _, v, _ in db.metrics(t0, 'reconnect_offline_ms')]}"]
    elif name == "M7":
        results = [(m.get("name"), (m.get("content") or "")[:60]) for m in msgs if m["role"] == "tool"]
        facts = db.q("select device_id, fact from facts where created>=?", (t0,))
        out += [f"memory tool results in order: {results}",
                f"facts stored during this test and still in the database: {facts or 'none'}"]
    elif name == "M8":
        users = [m for m in msgs if m["role"] == "user"]
        out += [f"turns started (user messages): {len(users)} {[(m.get('content') or '')[:40] for m in users]}",
                f"noise ignored: {count('ignored_noise', 'ignored_noise_while_busy')}",
                f"false barge-ins: {count('false_barge_in')}"]
    out.append(f"errors: {count('turn_error')}")
    out.append("messages since the test started:")
    out += [f"    {short(m)}" for m in msgs[-12:]] or ["    (none)"]
    return out


def save(results, stamp):
    out = HERE / "results"
    (out / f"{stamp}-manual.json").write_text(json.dumps(results, indent=2))
    lines = [f"# Manual acceptance tests M1-M8 ({results['started']})", "",
             "> Done by the owner in the browser; evidence read from the server database after each test.", "",
             "| # | Test | Verdict | Note |", "|---|---|---|---|"]
    for r in results["tests"]:
        lines.append(f"| {r['id']} | {r['title']} | {r['verdict']} | {r['note'].replace('|', '/')} |")
    for r in results["tests"]:
        lines += ["", f"## {r['id']}: {r['title']}", "", f"Pass when: {r['pass_when']}", "", "```", *r["evidence"], "```"]
    (out / f"{stamp}-manual.md").write_text("\n".join(lines) + "\n")
    return out / f"{stamp}-manual.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/speaker.db")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if not Path(a.db).exists():
        raise SystemExit(f"{a.db} not found: start the server first (uv run speaker)")
    db = DB(a.db)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    results = {"started": dt.datetime.now().isoformat(timespec="seconds"), "db": a.db, "tests": []}
    print("Open http://127.0.0.1:8765 in Chrome and click Start before the first test.\n")
    for tid, (title, steps, pass_when) in TESTS.items():
        if a.only and tid not in a.only:
            continue
        print("=" * 78, f"\n{tid}: {title}\n")
        for i, s in enumerate(steps, 1):
            print(f"  {i}. {s}")
        print(f"\n  Pass when: {pass_when}")
        if input("\nPress Enter to START this test (or type s + Enter to skip): ").strip().lower() == "s":
            results["tests"].append({"id": tid, "title": title, "pass_when": pass_when, "verdict": "skipped",
                                     "note": "", "evidence": []})
            save(results, stamp)
            continue
        t0 = time.time()
        input("Do the steps now. Press Enter when you are DONE: ")
        ev = evidence(tid, db, t0)
        print("\nWhat the server recorded:")
        print("\n".join("  " + line for line in ev))
        verdict = ""
        while verdict not in ("pass", "fail", "partial"):
            verdict = {"p": "pass", "f": "fail", "x": "partial"}.get(
                input("\nYour verdict: p = pass, f = fail, x = partly: ").strip().lower(), "")
        note = input("Short note (what you saw/heard; Enter for none): ").strip()
        results["tests"].append({"id": tid, "title": title, "pass_when": pass_when, "verdict": verdict,
                                 "note": note, "evidence": ev, "t_start": t0, "t_end": time.time()})
        path = save(results, stamp)
        print(f"saved to {path}\n")
    print("All done. Tell Claude the file name above.")


if __name__ == "__main__":
    main()
