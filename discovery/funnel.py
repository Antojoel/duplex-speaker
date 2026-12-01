"""Discovery funnel from an evidence log, counted the way MUST asks:
a person counts once, and a star, like or follower is not demand.

evidence.csv columns:
  date           YYYY-MM-DD
  person         stable pseudonymous id (e.g. reddit:u123, ha-forum:jdoe, interview:07); never a real name here
  channel        where you found them (reddit, ha-forum, interview, discord, ...)
  signal         problem | tried | returned | star | follow | like
  problem_tag    short tag for the unresolved problem (e.g. cant-interrupt, loses-context, echo, offline)
  quote          their own words (paraphrase if public, no personal data)
  link           where the evidence lives

Run:  uv run python -m discovery.funnel discovery/evidence.csv
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict

NOT_DEMAND = {"star", "follow", "like"}


def funnel(rows):
    people = defaultdict(set)
    tags = defaultdict(set)
    vanity = 0
    for r in rows:
        sig = r["signal"].strip().lower()
        if sig in NOT_DEMAND:
            vanity += 1
            continue
        p = r["person"].strip().lower()
        if not p:
            continue
        people[p].add(sig)
        if sig == "problem" and r.get("problem_tag"):
            tags[r["problem_tag"].strip().lower()].add(p)
    with_problem = {p for p, s in people.items() if "problem" in s}
    tried = {p for p, s in people.items() if "tried" in s}
    returned = {p for p, s in people.items() if "returned" in s}
    top = sorted(((len(v), k) for k, v in tags.items()), reverse=True)
    return {
        "unique_people": len(people),
        "people_with_problem": len(with_problem),
        "tried_prototype": len(tried),
        "returned": len(returned),
        "return_rate": round(len(returned) / len(tried), 2) if tried else None,
        "biggest_shared_problem": {"tag": top[0][1], "people": top[0][0]} if top else None,
        "problem_tags": {k: n for n, k in top},
        "ignored_vanity_signals": vanity,
        "progress_to_10000": f"{top[0][0] if top else 0} / 10000 people with the same unresolved problem",
    }


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "discovery/evidence.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for k, v in funnel(rows).items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
