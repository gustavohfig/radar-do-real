"""Integration test against the real Google News RSS: ONE request (one query, one recent day).

GDELT is not hit here: its API answers HTTP 429 to most requests, which would make the test flaky.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from ingestion import news_google_rss as g
from ingestion.common import make_session


@pytest.mark.network
def test_google_news_one_recent_day():
    day = datetime.now(g.PACIFIC).date() - timedelta(days=2)
    query = g.QUERIES["pt_cambio"]
    resp = g.fetch(make_session(), query, day)
    assert resp.status == 200
    records = g.parse_items(resp.text)
    assert 0 < len(records) <= g.ITEM_CAP
    rows = g.build_rows(records, query, day)
    w_start, w_end = g.window_bounds_utc(day)
    inside = [r for r in rows if w_start - timedelta(hours=1) <= r["published_at_utc"] <= w_end + timedelta(hours=1)]
    assert len(inside) >= 0.9 * len(rows), "after:/before: no longer a Pacific day?"
    for r in rows:
        assert r["url"].startswith("https://news.google.com/rss/articles/")
        assert r["title"] and r["published_precision"] in {"date", "datetime"}
        assert r["language"] == "pt-BR"
