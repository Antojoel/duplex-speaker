"""Invite codes for testers (used when the server runs with AUTH_REQUIRED=1).

Use the same DATA_DIR as the server, and set PUBLIC_URL to the address testers open:

  export DATA_DIR=data/testers PUBLIC_URL=https://your-tunnel.example.com
  uv run python -m speaker.invite add "Minji Kim"      # prints the personal link to send
  uv run python -m speaker.invite list                 # who came, on how many days, how many devices
  uv run python -m speaker.invite revoke <code>        # cuts that person off (open sockets within 10 s)

One invite = one person, so `list` counts people once and shows who came back on a later day.
"""

from __future__ import annotations

import argparse
import datetime as dt

from .config import Config
from .store import Store


def _when(ts):
    return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "-"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m speaker.invite", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add", help="create an invite for one person").add_argument("name")
    sub.add_parser("list", help="show invites and visits")
    sub.add_parser("revoke", help="disable an invite").add_argument("code")
    a = ap.parse_args(argv)

    cfg = Config()
    store = Store(cfg.db_path)
    if a.cmd == "add":
        code = store.add_invite(a.name)
        print(f"Invite for {a.name}:\n  {cfg.PUBLIC_URL.rstrip('/')}/join/{code}\n  (code: {code})")
        if not cfg.AUTH_REQUIRED:
            print("Note: AUTH_REQUIRED is off in this shell; the server must run with AUTH_REQUIRED=1 to ask for it.")
    elif a.cmd == "revoke":
        print("revoked" if store.revoke_invite(a.code) else "no active invite with that code")
    else:
        rows = store.invite_report()
        if not rows:
            print(f"no invites in {cfg.db_path}")
            return
        print(f"{'name':20} {'code':18} {'status':8} {'devices':>7} {'visits':>6} {'days':>4}  first visit       last visit")
        for name, code, revoked, devices, visits, days, first, last in rows:
            print(f"{name[:20]:20} {code:18} {'revoked' if revoked else 'active':8} {devices:7} {visits:6} {days:4}  "
                  f"{_when(first):17} {_when(last)}")
        people = [r for r in rows if r[4] > 0]
        returned = [r for r in rows if r[5] >= 2]
        print(f"\npeople who came: {len(people)} of {len(rows)} invited; came back on another day: {len(returned)}")


if __name__ == "__main__":
    main()
