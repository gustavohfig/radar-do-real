"""Gate of .github/workflows/backfill_gdelt.yml: yield to the daily pipeline when a forecast is overdue.

backfill_gdelt.yml shares the `daily-pipeline` concurrency group with daily.yml, where only ONE run can be
pending: a queued backfill can cancel a pending (delayed) daily/backup run. So a scheduled backfill is a no-op
whenever a daily backup run would still want to run, i.e. when the dashboard lacks the forecast that should
already exist.

It reuses scripts/daily_gate.py (unchanged): its `decide()` as a backup cron, its `published_as_of()` lookup and
its SGS endpoint/HTTP helper. One adjustment, and why: daily_gate compares the dashboard with the NEWEST PTAX.
On a weekday afternoon (the backfill runs at 16:41 and 19:41 UTC) today's PTAX is already out but its forecast is
only due at the 22:17 UTC primary run, so that comparison would say "missing" every weekday and the backfill would
only ever run on weekends. Here the reference is the newest PTAX dated BEFORE today (Brasilia date): its forecast
is overdue if not published yet, which is exactly when backup runs are still pending.

Rules (`gate`):
* not a scheduled run (workflow_dispatch) -> backfill runs (the operator decided);
* daily_gate.decide(...) says a backup run would do work -> backfill skips; this includes daily_gate's fail-open
  cases (BCB or GitHub lookup failed -> "run"), so when unsure the backfill yields to the daily.

Output: `run=true|false` and `reason=...` in $GITHUB_OUTPUT (and the step summary); always exits 0.

Usage (Actions): python3 scripts/backfill_gate.py   (env: EVENT_NAME, GITHUB_REPOSITORY, GH_TOKEN)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import date, datetime, timedelta, timezone

import daily_gate as dg  # same folder: scripts/ is sys.path[0] when this file is run as a script

logger = logging.getLogger("scripts.backfill_gate")

BRT = timezone(timedelta(hours=-3))  # Brasilia, no DST since 2019
BACKUP_MARK = "backfill_gdelt"       # any schedule string that is not the primary cron = "backup" in decide()
PRIMARY_MARK = "primary"


def previous_ptax_date(today_brt: date) -> date | None:
    """Newest PTAX date (SGS series 1) strictly before `today_brt`; None if the lookup fails."""
    start = today_brt - timedelta(days=15)  # covers any holiday stretch, as in daily_gate.ptax_last_date
    raw = dg._get(dg.SGS_URL.format(start=start.strftime("%d/%m/%Y"), end=today_brt.strftime("%d/%m/%Y")),
                  {"Accept": "application/json"})
    try:
        days = [datetime.strptime(r["data"], "%d/%m/%Y").date() for r in json.loads(raw or b"null")]
        return max(d for d in days if d < today_brt)
    except (ValueError, TypeError, KeyError):
        logger.warning("resposta inesperada do SGS (sem JSON de datas)")
        return None


def gate(event: str, ptax_prev: date | None, published: date | None) -> tuple[bool, str]:
    """(run the backfill?, reason). Pure: every lookup already done (None = failed or missing)."""
    if event != "schedule":
        return True, f"evento {event}: backfill roda"
    daily_wants, reason = dg.decide("schedule", BACKUP_MARK, PRIMARY_MARK, ptax_prev, published)
    if daily_wants:
        return False, f"cede a vez ao daily ({reason})"
    return True, f"daily em dia ({reason})"


def main() -> int:
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    event = os.environ.get("EVENT_NAME", "")
    ptax = pub = None
    if event == "schedule":
        ptax = previous_ptax_date(datetime.now(BRT).date())
        pub = dg.published_as_of(os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GH_TOKEN"))
    run, reason = gate(event, ptax, pub)
    print(f"run={str(run).lower()} | {reason}")
    dg._write("GITHUB_OUTPUT", f"run={str(run).lower()}\nreason={reason}\n")
    dg._write("GITHUB_STEP_SUMMARY", f"**Portão do backfill:** {'roda' if run else 'pula'} ({reason})\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
