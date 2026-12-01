"""SQLite persistence: sessions, turns (working memory), facts (persistent memory with
consent + retention), background jobs, and telemetry. One file, easy to inspect:

    sqlite3 data/speaker.db "select * from metrics order by ts desc limit 20"
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time

SCHEMA = """
create table if not exists devices (
  device_id text primary key, first_seen real, last_seen real, sessions int default 0
);
create table if not exists sessions (
  session_id text primary key, device_id text, started real, last_active real,
  memory_consent int default 0, ended int default 0
);
create table if not exists turns (
  id integer primary key autoincrement, session_id text, ts real,
  message text                    -- one internal LLM message as JSON
);
create table if not exists facts (
  id integer primary key autoincrement, device_id text, fact text,
  created real, expires real
);
create table if not exists jobs (
  job_id text primary key, session_id text, kind text, args text,
  status text, result text, created real, finished real, delivered int default 0
);
create table if not exists metrics (
  id integer primary key autoincrement, ts real, session_id text, device_id text,
  name text, value real, extra text
);
create index if not exists idx_turns_session on turns(session_id, id);
create index if not exists idx_metrics_name on metrics(name, ts);
"""


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def q(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    # -- devices & sessions --------------------------------------------------
    def touch_device(self, device_id: str, new_session: bool):
        now = time.time()
        with self.lock:
            self.db.execute(
                "insert into devices(device_id, first_seen, last_seen, sessions) values(?,?,?,?) "
                "on conflict(device_id) do update set last_seen=excluded.last_seen, "
                "sessions=sessions + ?", (device_id, now, now, 1 if new_session else 0, 1 if new_session else 0))

    def upsert_session(self, session_id, device_id, consent: bool):
        now = time.time()
        with self.lock:
            self.db.execute(
                "insert into sessions(session_id, device_id, started, last_active, memory_consent) values(?,?,?,?,?) "
                "on conflict(session_id) do update set last_active=excluded.last_active, memory_consent=excluded.memory_consent",
                (session_id, device_id, now, now, int(consent)))

    def get_session(self, session_id):
        rows = self.q("select device_id, memory_consent from sessions where session_id=?", (session_id,))
        return rows[0] if rows else None

    def device_consent(self, device_id) -> bool:
        rows = self.q("select memory_consent from sessions where device_id=? order by last_active desc limit 1", (device_id,))
        return bool(rows and rows[0][0])

    # -- working memory ------------------------------------------------------
    def add_message(self, session_id, message: dict):
        self.q("insert into turns(session_id, ts, message) values(?,?,?)", (session_id, time.time(), json.dumps(message)))

    def history(self, session_id) -> list[dict]:
        return [json.loads(r[0]) for r in self.q("select message from turns where session_id=? order by id", (session_id,))]

    def recent_sessions(self, device_id, exclude, limit=3):
        rows = self.q("select session_id from sessions where device_id=? and session_id!=? order by last_active desc limit ?",
                      (device_id, exclude, limit))
        return [r[0] for r in rows]

    # -- persistent memory (consent + retention) -------------------------------
    def add_fact(self, device_id, fact, retention_days):
        now = time.time()
        self.q("insert into facts(device_id, fact, created, expires) values(?,?,?,?)",
               (device_id, fact, now, now + retention_days * 86400))

    def facts(self, device_id) -> list[str]:
        return [r[0] for r in self.q("select fact from facts where device_id=? and expires>? order by id",
                                     (device_id, time.time()))]

    def forget(self, device_id) -> int:
        n = len(self.facts(device_id))
        self.q("delete from facts where device_id=?", (device_id,))
        return n

    def purge_expired(self) -> int:
        with self.lock:
            cur = self.db.execute("delete from facts where expires<=?", (time.time(),))
            return cur.rowcount

    # -- background jobs ----------------------------------------------------
    def add_job(self, job_id, session_id, kind, args):
        self.q("insert into jobs(job_id, session_id, kind, args, status, created) values(?,?,?,?,?,?)",
               (job_id, session_id, kind, json.dumps(args), "running", time.time()))

    def finish_job(self, job_id, status, result):
        self.q("update jobs set status=?, result=?, finished=? where job_id=?", (status, result, time.time(), job_id))

    def undelivered_jobs(self, session_id):
        return self.q("select job_id, kind, result from jobs where session_id=? and status='done' and delivered=0", (session_id,))

    def mark_delivered(self, job_id):
        self.q("update jobs set delivered=1 where job_id=?", (job_id,))

    # -- telemetry ------------------------------------------------------------
    def metric(self, session_id, device_id, name, value, **extra):
        self.q("insert into metrics(ts, session_id, device_id, name, value, extra) values(?,?,?,?,?,?)",
               (time.time(), session_id, device_id, name, float(value), json.dumps(extra) if extra else None))
