# Discovery plan: first 100 people, then 10,000

> DRAFT. Edit this into your own plan before sharing it. Nothing here is evidence yet;
> evidence goes in `evidence.csv` and is counted by `funnel.py`.

## The problem I am testing
People who use voice assistants every day hit the same failures: they cannot interrupt it,
it forgets what they were doing when the network blips, and it mishears in a noisy room.
The hypothesis: a speaker that handles interruptions and reconnects without losing
context is something these people would come back to.

## How a person is counted
- One row per piece of evidence, one stable pseudonymous id per person.
- `problem` = they described the failure in their own words.
- `tried` = they used the prototype. `returned` = they used it again on a later day.
- Stars, likes and followers are logged but never counted as demand.

## First 100 (where I would look)
| Channel | Why these people | What I do |
|---|---|---|
| Home Assistant community, voice and Assist threads | They build voice setups and post exactly where they break | Read existing threads, log people already describing the problem, ask follow-up questions |
| r/amazonecho, r/googlehome, r/HomeAssistant | Daily smart speaker users complaining in public | Search for "interrupt", "stop talking", "forgets", "lost connection"; log, then message |
| Families caring for elderly parents (Bengaluru, my own network) | Voice is the easiest interface for them; failures hurt most | 20-minute interviews; let them try the prototype |
| Teams using voice in meetings | Matches the AX Speaker use cases (notes, summaries) | Short interviews with 10 people at Bengaluru startups |

Target: 100 unique people with a logged `problem` row, and at least 15 who `tried`.

## From 100 to 10,000
1. Find the single biggest shared `problem_tag` from the first 100.
2. Publish the measurement (before and after numbers from `bench/`) as an open write-up on that exact problem,
   in the communities where those people already are.
3. Open-source the fix as a small component (e.g. barge-in + resume for Home Assistant voice), so people
   can try it on their own setup, and every install is a chance to log `tried` and `returned`.
4. Track weekly: unique people with the problem, tried, returned. Stop or change direction if the return rate is low.
