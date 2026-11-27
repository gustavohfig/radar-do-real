"""Integration tests against the real Focus, FRED and Yahoo APIs: ONE small request per source."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone

import pytest

from ingestion import bcb_focus, fred, yahoo
from ingestion.common import make_session


@pytest.mark.network
def test_focus_single_small_page():
    since = date.today() - timedelta(days=21)
    dataset = bcb_focus.DATASETS["annual_cambio"]
    url = f"{bcb_focus.BASE_URL}/{dataset.endpoint}?{bcb_focus.build_query(dataset, since, 0, top=20)}"
    resp = bcb_focus.get_with_retry(make_session(), url, {}, timeout_s=60.0)
    records = resp.json()["value"]
    assert 0 < len(records) <= 20
    rows = bcb_focus.parse_records(dataset, records, 0)
    for r in rows:
        assert r["indicator"] == "Câmbio"
        assert r["date"] >= since
        assert 0.5 < r["median"] < 15


@pytest.mark.network
def test_fred_single_request_no_key_leak():
    try:
        key = fred.load_api_key()
    except RuntimeError:
        pytest.skip("FRED_API_KEY not configured")
    end = datetime.now(timezone.utc).date()
    resp, records = fred.fetch_series(make_session(), key, "DGS10", end - timedelta(days=14), end)
    assert key not in resp.url and "api_key=***" in resp.url
    assert key not in resp.text
    rows = fred.parse_records("DGS10", records)
    assert rows
    for r in rows:
        assert r["value"] is None or 0 < r["value"] < 20


@pytest.mark.network
def test_yahoo_single_daily_request():
    end = datetime.now(timezone.utc).date()
    h, meta = yahoo.fetch_history("USDBRL=X", "1d", end - timedelta(days=10), end)
    recs = yahoo.frame_to_records(h)
    assert recs
    tz = meta["history_metadata"]["exchangeTimezoneName"]
    for r in recs:
        row = yahoo.parse_record("USDBRL=X", r, tz, meta["history_metadata"].get("currency"))
        assert row["close"] is None or 3 < row["close"] < 10
