"""Integration test against the real BCB SGS API (a single request: the WAF bans bursts)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from ingestion.bcb_sgs import Window, fetch_window, parse_records
from ingestion.common import make_session


@pytest.mark.network
def test_fetch_recent_ptax_single_request():
    end = date.today()
    window = Window(end - timedelta(days=14), end)
    resp, records = fetch_window(make_session(), 1, window)
    assert resp.status == 200
    rows = parse_records(1, records)
    assert len(rows) >= 5
    for _, d, v, raw in rows:
        assert window.start <= d <= window.end
        assert d.weekday() < 5
        assert 0.5 < v < 15
        assert raw
