"""BCB Focus market expectations (Olinda OData API) -> bronze JSON + DuckDB.

Datasets loaded (see ingestion/README.md for the API findings and the choice):
* ExpectativasMercadoAnuais: Cambio, Selic, IPCA (year-end expectations per reference year).
* ExpectativaMercadoMensais: Cambio (month-end USD/BRL expectation; the shortest FX horizon).
* ExpectativasMercadoSelic: Selic per Copom meeting (expected rate path, reference "R8/2026").

Key API facts:
* No API key. OData v4: $filter, $select, $orderby, $top, $skip, $format=json.
* Spaces in the query MUST be encoded as %20: requests' default '+' makes Olinda answer
  HTTP 400 "The types 'Edm.Boolean' and 'Edm.String' are not compatible.", so the query
  string is built here with urllib.parse.quote.
* $count=true answers HTTP 500 "Erro desconhecido"; it is not used.
* No server-side page cap was observed (a full dataset comes back in one response), but we
  page with $top/$skip and a deterministic $orderby to keep requests and bronze files small.

Usage:
    python -m ingestion.bcb_focus                 # incremental (or full history if empty)
    python -m ingestion.bcb_focus --full          # re-read the whole history
    python -m ingestion.bcb_focus --dataset annual_cambio
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import duckdb
import pandas as pd
import requests

from ingestion.bronze_upsert import UpsertCounts, stamp_frame, upsert_frame
from ingestion.common import (
    BRONZE_DIR,
    DEFAULT_DB_PATH,
    HttpResponse,
    connect_db,
    get_with_retry,
    make_session,
    setup_logging,
    write_immutable_json,
)

logger = logging.getLogger("ingestion.bcb_focus")

BASE_URL = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata"
SOURCE = "bcb_focus"
PAGE_SIZE = 10_000
DEFAULT_LOOKBACK_DAYS = 14  # Focus is refreshed weekly (Monday report); re-read two weeks
REQUEST_PAUSE_S = 1.5  # Olinda is a BCB host too; stay polite


@dataclass(frozen=True)
class Dataset:
    """One (OData entity set, indicator) pair loaded into bronze.bcb_focus."""

    name: str
    endpoint: str
    indicator: str
    reference_field: str  # DataReferencia for annual/monthly, Reuniao for Selic meetings

    @property
    def orderby(self) -> str:
        """Deterministic ordering so $skip paging is stable."""
        return f"Data,{self.reference_field},baseCalculo"


DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in (
        Dataset("annual_cambio", "ExpectativasMercadoAnuais", "Câmbio", "DataReferencia"),
        Dataset("annual_selic", "ExpectativasMercadoAnuais", "Selic", "DataReferencia"),
        Dataset("annual_ipca", "ExpectativasMercadoAnuais", "IPCA", "DataReferencia"),
        Dataset("monthly_cambio", "ExpectativaMercadoMensais", "Câmbio", "DataReferencia"),
        Dataset("selic_meeting", "ExpectativasMercadoSelic", "Selic", "Reuniao"),
    )
}

TABLE = "bronze.bcb_focus"
KEY_COLS = ["endpoint", "indicator", "indicator_detail", "date", "reference", "calc_base"]
COLUMNS = KEY_COLS + ["mean", "median", "std_dev", "min", "max", "respondents",
                      "record_raw", "source_file", "loaded_at"]
DDL = f"""
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE TABLE IF NOT EXISTS {TABLE} (
    endpoint          VARCHAR   NOT NULL,  -- OData entity set
    indicator         VARCHAR   NOT NULL,  -- Indicador (e.g. 'Câmbio')
    indicator_detail  VARCHAR   NOT NULL,  -- IndicadorDetalhe, '' when null in the API
    date              DATE      NOT NULL,  -- Data: day the statistic refers to (not publication)
    reference         VARCHAR   NOT NULL,  -- DataReferencia ('2026', '11/2026') or Reuniao ('R8/2026')
    calc_base         INTEGER   NOT NULL,  -- baseCalculo: 0 = answers of last 30 days, 1 = last 5 business days
    mean              DOUBLE,
    median            DOUBLE,
    std_dev           DOUBLE,
    min               DOUBLE,              -- null in early history
    max               DOUBLE,
    respondents       INTEGER,             -- null in early history
    record_raw        VARCHAR   NOT NULL,  -- canonical JSON of the API record (change detection)
    source_file       VARCHAR   NOT NULL,
    loaded_at         TIMESTAMP NOT NULL,  -- UTC; last insert or change of record_raw
    PRIMARY KEY (endpoint, indicator, indicator_detail, date, reference, calc_base)
);
"""


@dataclass(frozen=True)
class DatasetStats:
    """Outcome of one dataset run. fetched = duplicates + inserted + updated + unchanged."""

    dataset: str
    pages: int
    fetched: int
    duplicates: int
    counts: UpsertCounts


def build_query(dataset: Dataset, since: date | None, skip: int, top: int = PAGE_SIZE) -> str:
    """OData query string with %20-encoded spaces (Olinda rejects '+')."""
    flt = f"Indicador eq '{dataset.indicator}'"
    if since is not None:
        flt += f" and Data ge '{since.isoformat()}'"
    params = {
        "$filter": flt,
        "$orderby": dataset.orderby,
        "$top": str(top),
        "$skip": str(skip),
        "$format": "json",
    }
    return "&".join(f"{quote(k)}={quote(v, safe=',')}" for k, v in params.items())


def fetch_page(session: requests.Session, dataset: Dataset, since: date | None, skip: int) -> tuple[HttpResponse, list[dict[str, Any]]]:
    """Fetch one OData page; returns the response and its 'value' list."""
    url = f"{BASE_URL}/{dataset.endpoint}?{build_query(dataset, since, skip)}"
    resp = get_with_retry(session, url, {}, timeout_s=180.0)
    body = resp.json()
    if not isinstance(body, dict) or not isinstance(body.get("value"), list):
        raise RuntimeError(f"unexpected Olinda payload for {dataset.name}: {str(body)[:200]}")
    return resp, body["value"]


def _opt_float(value: Any) -> float | None:
    """JSON number -> float, None stays None; rejects non-finite values."""
    if value is None:
        return None
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"non-finite value {value!r}")
    return out


def parse_record(dataset: Dataset, rec: dict[str, Any]) -> dict[str, Any]:
    """Validate and type one Olinda record into the bronze.bcb_focus columns (minus lineage)."""
    indicator = rec.get("Indicador", rec.get("indicador"))
    if indicator != dataset.indicator:
        raise ValueError(f"indicator {indicator!r} != {dataset.indicator!r}")
    respondents = rec.get("numeroRespondentes")
    calc_base = rec["baseCalculo"]
    if not isinstance(calc_base, int):
        raise TypeError(f"baseCalculo {calc_base!r} is not an int")
    reference = rec[dataset.reference_field]
    if not reference:
        raise ValueError(f"empty {dataset.reference_field}")
    return {
        "endpoint": dataset.endpoint,
        "indicator": indicator,
        "indicator_detail": rec.get("IndicadorDetalhe") or "",
        "date": date.fromisoformat(rec["Data"]),
        "reference": str(reference),
        "calc_base": calc_base,
        "mean": _opt_float(rec.get("Media")),
        "median": _opt_float(rec.get("Mediana")),
        "std_dev": _opt_float(rec.get("DesvioPadrao")),
        "min": _opt_float(rec.get("Minimo")),
        "max": _opt_float(rec.get("Maximo")),
        "respondents": None if respondents is None else int(respondents),
        "record_raw": json.dumps(rec, sort_keys=True, ensure_ascii=False),
    }


def parse_records(dataset: Dataset, records: list[dict[str, Any]], skip: int) -> list[dict[str, Any]]:
    """Parse a page; any bad record fails the page with dataset/offset context."""
    rows = []
    for idx, rec in enumerate(records):
        try:
            rows.append(parse_record(dataset, rec))
        except (KeyError, ValueError, TypeError) as exc:
            msg = (f"{dataset.name} record #{skip + idx} {str(rec)[:200]} "
                   f"({type(exc).__name__}: {exc})")
            base = next(t for t in (KeyError, TypeError, ValueError) if isinstance(exc, t))
            raise base(msg) from exc
    return rows


def bronze_path(dataset: Dataset, since: date | None, skip: int, run_ts: datetime) -> Path:
    """Immutable bronze file path for one page of one run."""
    stamp = run_ts.strftime("%Y%m%dT%H%M%S%fZ")
    since_tag = since.strftime("%Y%m%d") if since else "full"
    return BRONZE_DIR / SOURCE / f"dataset={dataset.name}" / f"{stamp}_since{since_tag}_skip{skip:07d}.json"


def persist_bronze(dataset: Dataset, since: date | None, skip: int, run_ts: datetime,
                   resp: HttpResponse, records: list[dict[str, Any]]) -> Path:
    """Write the original OData response plus ingestion metadata."""
    path = bronze_path(dataset, since, skip, run_ts)
    payload = {
        "metadata": {
            "source": SOURCE,
            "dataset": dataset.name,
            "endpoint": dataset.endpoint,
            "indicator": dataset.indicator,
            "ingested_at_utc": run_ts.isoformat(),
            "url": resp.url,
            "http_status": resp.status,
            "since": since.isoformat() if since else None,
            "skip": skip,
            "top": PAGE_SIZE,
            "record_count": len(records),
        },
        "response": resp.json(),
    }
    write_immutable_json(path, payload)
    return path


def ensure_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create schema/table if missing."""
    con.execute(DDL)


def last_loaded_date(con: duckdb.DuckDBPyConnection, dataset: Dataset) -> date | None:
    """Most recent Data already loaded for the dataset."""
    # An aggregate without GROUP BY always returns exactly one row (max is NULL when empty).
    [(last,)] = con.execute(
        f"SELECT max(date) FROM {TABLE} WHERE endpoint = ? AND indicator = ?",
        [dataset.endpoint, dataset.indicator],
    ).fetchall()
    return last


def resolve_since(con: duckdb.DuckDBPyConnection, dataset: Dataset, full: bool, lookback_days: int) -> date | None:
    """None = full history; otherwise last loaded date minus the lookback."""
    if full:
        return None
    last = last_loaded_date(con, dataset)
    return None if last is None else last - timedelta(days=lookback_days)


def build_frame(rows: list[dict[str, Any]], path: Path, run_ts: datetime) -> pd.DataFrame:
    """Rows of one page -> frame with table columns, deduped on the key (last wins)."""
    frame = pd.DataFrame(rows, columns=[c for c in COLUMNS if c not in ("source_file", "loaded_at")])
    frame = frame.drop_duplicates(KEY_COLS, keep="last")
    frame["respondents"] = frame["respondents"].astype("Int32")
    return stamp_frame(frame, path, run_ts)[COLUMNS]


def ingest_dataset(con: duckdb.DuckDBPyConnection, session: requests.Session, dataset: Dataset,
                   full: bool = False, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> DatasetStats:
    """Page through one dataset, persist each page to bronze and upsert it (own transaction)."""
    run_ts = datetime.now(timezone.utc)
    since = resolve_since(con, dataset, full, lookback_days)
    logger.info("%s (%s / %s): since %s", dataset.name, dataset.endpoint, dataset.indicator, since or "start")
    skip = pages = fetched = duplicates = 0
    counts = UpsertCounts()
    while True:
        if pages:
            time.sleep(REQUEST_PAUSE_S)
        resp, records = fetch_page(session, dataset, since, skip)
        pages += 1
        if not records and skip > 0:
            break  # previous page was exactly PAGE_SIZE long; nothing more (no file written)
        path = persist_bronze(dataset, since, skip, run_ts, resp, records)
        frame = build_frame(parse_records(dataset, records, skip), path, run_ts)
        page_counts = upsert_frame(con, TABLE, frame, KEY_COLS, "record_raw")
        dup = len(records) - len(frame)
        logger.info("%s skip=%d: %d records, %d dup (%s) -> %s",
                    dataset.name, skip, len(records), dup, page_counts, path.name)
        fetched, duplicates, counts = fetched + len(records), duplicates + dup, counts + page_counts
        if len(records) < PAGE_SIZE:
            break
        skip += PAGE_SIZE
    stats = DatasetStats(dataset.name, pages, fetched, duplicates, counts)
    logger.info("%s done: %s", dataset.name, stats)
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description="Ingest BCB Focus expectations into bronze (JSON + DuckDB).")
    p.add_argument("--dataset", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    p.add_argument("--full", action="store_true", help="re-read the full history instead of incremental")
    p.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def run(con: duckdb.DuckDBPyConnection, names: list[str], full: bool = False,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[DatasetStats]:
    """Ingest the named datasets sequentially on an open connection."""
    ensure_table(con)
    session = make_session()
    results = []
    for i, name in enumerate(names):
        if i:
            time.sleep(REQUEST_PAUSE_S)
        results.append(ingest_dataset(con, session, DATASETS[name], full, lookback_days))
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    setup_logging(args.log_level)
    with connect_db(args.db) as con:
        results = run(con, args.dataset, args.full, args.lookback_days)
    for s in results:
        print(f"dataset={s.dataset} pages={s.pages} fetched={s.fetched} duplicates={s.duplicates} "
              f"inserted={s.counts.inserted} updated={s.counts.updated} unchanged={s.counts.unchanged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
