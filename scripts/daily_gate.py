"""Decide whether a run of .github/workflows/daily.yml must do the full pipeline or can stop right away.

GitHub delays scheduled runs by hours (seen: +12h39 and +19h on 30/11 and 01/12/2026). daily.yml therefore has
one PRIMARY cron (22:17 UTC, the historical time) and several BACKUP crons through the night. A backup run only
does real work when the dashboard still lacks the forecast for the newest PTAX; otherwise it is a no-op (no state
download, no Gemini call, no 58 MB state upload).

Rules (`decide`):

* not a scheduled run (workflow_dispatch) -> always run;
* the primary cron -> always run (it is the daily download that `bronze.fred_first_seen` relies on, holidays
  included, exactly as before the backup crons existed);
* a backup cron -> skip only when the `as_of_date` published on the `data` branch (site_data/latest.json) is
  already >= the date of the newest PTAX on the BCB (SGS series 1, the source of the gold). The `data` branch only
  moves on a green run, so "published" means "produced by a run in which every required step passed".
  Any lookup failure (BCB down, WAF, GitHub API, missing file) -> run (fail open: a redundant run is cheap and
  idempotent; a missing forecast is not).

Output: `run=true|false` and `reason=...` in $GITHUB_OUTPUT (and a line in the step summary); always exits 0.

Usage (Actions): python scripts/daily_gate.py   (env: EVENT_NAME, EVENT_SCHEDULE, PRIMARY_CRON,
                                                 GITHUB_REPOSITORY, GH_TOKEN)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

logger = logging.getLogger("scripts.daily_gate")

# Same endpoint shape as ingestion/bcb_sgs.py (the `/ultimos/N` variant answered HTTP 304 without a body).
SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados?formato=json&dataInicial={start}&dataFinal={end}"
LATEST_API = "https://api.github.com/repos/{repo}/contents/site_data/latest.json?ref=data"
TIMEOUT_S = 15
RETRIES = 3


def decide(event: str, schedule: str | None, primary_cron: str, ptax_last: date | None,
           published_as_of: date | None) -> tuple[bool, str]:
    """(run?, reason). Pure function: every lookup already done (None = lookup failed or missing)."""
    if event != "schedule":
        return True, f"evento {event}: sempre roda"
    if (schedule or "").strip() == primary_cron.strip():
        return True, "cron principal: sempre roda"
    if ptax_last is None:
        return True, "PTAX mais recente indisponível (BCB): roda por segurança"
    if published_as_of is None:
        return True, "latest.json publicado indisponível: roda por segurança"
    if published_as_of >= ptax_last:
        return False, (f"painel já tem a previsão com dados até {published_as_of.isoformat()} "
                       f"(PTAX mais recente: {ptax_last.isoformat()}): nada a fazer")
    return True, (f"falta a previsão: painel em {published_as_of.isoformat()}, "
                  f"PTAX mais recente {ptax_last.isoformat()}")


def _get(url: str, headers: dict[str, str] | None = None) -> bytes | None:
    """GET with timeout and backoff; None on failure (404 is final). Never logs headers (token)."""
    req = urllib.request.Request(url, headers={"User-Agent": "radar-do-real-gate", **(headers or {})})
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            logger.warning("GET %s -> HTTP %s", url.split("?")[0], e.code)
            if e.code == 404:
                return None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            logger.warning("GET %s falhou: %s", url.split("?")[0], type(e).__name__)
        if attempt < RETRIES - 1:  # no pointless wait after the last attempt
            time.sleep(2 ** attempt)
    return None


def ptax_last_date() -> date | None:
    """Date of the newest PTAX sell value on SGS series 1 (format [{"data": "dd/mm/aaaa", "valor": "..."}])."""
    end = datetime.now(timezone.utc).date() + timedelta(days=1)  # BRT date is never ahead of UTC + 1 day
    start = end - timedelta(days=15)  # covers any holiday stretch (Carnaval, year end)
    raw = _get(SGS_URL.format(start=start.strftime("%d/%m/%Y"), end=end.strftime("%d/%m/%Y")),
               {"Accept": "application/json"})
    try:
        rows = json.loads(raw or b"null")
        return max(datetime.strptime(r["data"], "%d/%m/%Y").date() for r in rows)
    except (ValueError, TypeError, KeyError, IndexError):
        logger.warning("resposta inesperada do SGS (sem JSON de datas)")
        return None


def published_as_of(repo: str, token: str | None) -> date | None:
    """as_of_date of site_data/latest.json on the `data` branch (contents API: no raw CDN cache)."""
    headers = {"Accept": "application/vnd.github.raw+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    raw = _get(LATEST_API.format(repo=repo), headers)
    try:
        return date.fromisoformat(str(json.loads(raw or b"null")["as_of_date"])[:10])
    except (ValueError, TypeError, KeyError):
        return None


def _write(path_env: str, text: str) -> None:
    path = os.environ.get(path_env)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)


def main() -> int:
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    event = os.environ.get("EVENT_NAME", "")
    schedule = os.environ.get("EVENT_SCHEDULE")
    primary = os.environ.get("PRIMARY_CRON", "")
    ptax = pub = None
    if event == "schedule" and (schedule or "").strip() != primary.strip():  # lookups only for backup crons
        ptax = ptax_last_date()
        pub = published_as_of(os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GH_TOKEN"))
    run, reason = decide(event, schedule, primary, ptax, pub)
    print(f"run={str(run).lower()} | {reason}")
    _write("GITHUB_OUTPUT", f"run={str(run).lower()}\nreason={reason}\n")
    _write("GITHUB_STEP_SUMMARY", f"**Portão:** {'roda' if run else 'pula'} ({reason}). Cron: `{schedule or '-'}`\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
