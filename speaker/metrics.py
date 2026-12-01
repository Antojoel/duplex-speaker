"""Turns raw metric rows into the numbers MUST asks for: latency, interruption
behaviour, context retention, reconnect success, session cost and repeat usage."""

from __future__ import annotations

import json
import time

import numpy as np


def _pct(vals, p):
    return round(float(np.percentile(vals, p)), 1) if vals else None


def summarize(store, session_id: str | None = None, since: float | None = None) -> dict:
    """session_id / since (unix time) narrow the metric rows; the bench passes its start time so a
    run's numbers are not mixed with earlier sessions. Device counts always cover the whole database."""
    conds, args = [], []
    if session_id:
        conds.append("session_id=?")
        args.append(session_id)
    if since is not None:
        conds.append("ts>=?")
        args.append(since)
    where = ("where " + " and ".join(conds)) if conds else ""
    rows = store.q(f"select name, value, extra from metrics {where}", tuple(args))
    by: dict[str, list[float]] = {}
    extras: dict[str, list[dict]] = {}
    for name, value, extra in rows:
        by.setdefault(name, []).append(value)
        extras.setdefault(name, []).append(json.loads(extra) if extra else {})

    def dist(name):
        v = by.get(name, [])
        return {"n": len(v), "p50": _pct(v, 50), "p95": _pct(v, 95), "max": round(max(v), 1) if v else None}

    barge = extras.get("barge_in", [])
    week = time.time() - 7 * 86400
    devices = store.q("select device_id, first_seen, last_seen, sessions from devices")
    returning = [d for d in devices if d[3] >= 2]
    return {
        "latency_ms": {
            "voice_to_voice": dist("voice_to_voice_ms"),
            "stt": dist("stt_ms"),
            "llm_first_token": dist("llm_first_token_ms"),
            "tts_first_sentence": dist("tts_first_ms"),
            "tool": dist("tool_ms"),
        },
        "interruptions": {
            "barge_ins": len(barge),
            "during_tool_call": sum(1 for e in barge if e.get("during_tool")),
            "false_barge_ins": len(by.get("false_barge_in", [])),
            "noise_ignored": len(by.get("ignored_noise", [])) + len(by.get("ignored_noise_while_busy", [])),
            "stop_sent_ms": dist("barge_in_stop_sent_ms"),
            "cancel_complete_ms": dist("barge_in_cancel_ms"),
        },
        "reconnects": {
            "count": len(by.get("reconnect_offline_ms", [])),
            "offline_ms": dist("reconnect_offline_ms"),
            "context_restored_turns": dist("context_restored_turns"),
            "resumed_sentences": int(sum(by.get("resumed_sentences", []))),
            "unheard_at_turn_end": int(sum(by.get("unheard_at_turn_end", []))),
        },
        "cost": {
            "last_session_cost_usd": round(by["session_cost_usd"][-1], 5) if by.get("session_cost_usd") else 0.0,
        },
        "errors": len(by.get("turn_error", [])),
        "repeat_usage": {
            "devices": len(devices),
            "returning_devices": len(returning),
            "active_last_7d": sum(1 for d in devices if d[2] >= week),
        },
    }
