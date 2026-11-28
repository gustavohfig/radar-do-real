"""News timing rule shared by ml/news.py and the explanation payload: no news is used before it was knowable."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from enrichment.explain import filter_available_news
from ml.news import assign_feature_date, news_daily_features

# Thu 26/11, Fri 27/11, Mon 30/11, Tue 01/12, Wed 02/12 (20/11 holiday is simply absent from the calendar)
DAYS = pd.Series(pd.to_datetime(["2026-11-19", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27",
                                 "2026-11-30", "2026-12-01", "2026-12-02"]))


def news(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """(news_id, published_at_utc naive, precision)."""
    return pd.DataFrame([{"news_id": i, "published_at_utc": pd.Timestamp(t), "published_precision": p,
                          "relevance": 0.9, "confidence": 0.9, "direction_brl": "enfraquece_real",
                          "title": f"t {i}", "publisher": "X", "topic": "fiscal_br"} for i, t, p in rows])


@pytest.mark.parametrize("utc, precision, expected", [
    ("2026-11-26 15:59", "second", "2026-11-27"),   # 12:59 BRT, before the PTAX cutoff -> D=26, +1 -> 27
    ("2026-11-26 16:00", "second", "2026-11-30"),   # 13:00 BRT exactly: not before the cutoff -> D=27, +1 -> 30
    ("2026-11-26 23:30", "second", "2026-11-30"),   # 20:30 BRT -> D+2 in business days
    ("2026-11-27 02:30", "second", "2026-11-30"),   # 23:30 BRT of 26/11 (UTC already the 27th)
    ("2026-11-26 07:00", "date", "2026-11-30"),     # fake 07:00 UTC stamp: counts as end of day 26/11
    ("2026-11-28 12:00", "second", "2026-12-01"),   # Saturday -> first cutoff Monday 30 -> +1 -> Tuesday
    ("2026-11-19 18:00", "second", "2026-11-24"),   # Thu 15:00 BRT, 20/11 holiday -> D=23/11, +1 -> 24/11
])
def test_assign_feature_date(utc, precision, expected) -> None:
    got = assign_feature_date(news([("a", utc, precision)]), DAYS).iloc[0]
    assert got == pd.Timestamp(expected)


def test_lag_zero_and_past_calendar_end() -> None:
    n = news([("a", "2026-11-26 15:00", "second"), ("b", "2026-12-02 17:00", "second")])
    out = assign_feature_date(n, DAYS, lag_bdays=0)
    assert out.iloc[0] == pd.Timestamp("2026-11-26") and pd.isna(out.iloc[1])


def test_filter_available_news_never_uses_news_after_as_of() -> None:
    n = news([("before13", "2026-11-25 15:00", "second"),    # 12:00 BRT 25/11 -> usable 26/11
              ("after13", "2026-11-25 17:00", "second"),     # 14:00 BRT 25/11 -> usable 27/11
              ("evening26", "2026-11-26 23:00", "second"),   # night of 26/11 -> 30/11
              ("dateonly26", "2026-11-26 07:00", "date"),    # -> 30/11
              ("future", "2026-11-29 12:00", "second")])
    got = set(filter_available_news(n, DAYS, date(2026, 11, 26))["news_id"])
    assert got == {"before13"}
    assert set(filter_available_news(n, DAYS, date(2026, 11, 27))["news_id"]) == {"before13", "after13"}
    assert set(filter_available_news(n, DAYS, date(2026, 11, 30))["news_id"]) == {"before13", "after13", "evening26",
                                                                                 "dateonly26"}


def test_filter_window_and_max_items() -> None:
    rows = [(f"n{i}", "2026-11-18 12:00", "second") for i in range(3)] + \
           [(f"m{i}", "2026-11-24 12:00", "second") for i in range(8)]
    # n*: usable 23/11; m*: usable 25/11 (same score -> most recent first)
    out = filter_available_news(news(rows), DAYS, date(2026, 11, 27), window_bdays=5, max_items=5)
    assert len(out) == 5 and all(i.startswith("m") for i in out["news_id"])
    assert filter_available_news(news(rows), DAYS, date(2026, 11, 27), window_bdays=2).empty
    assert filter_available_news(news(rows), DAYS, date(2026, 12, 2), window_bdays=5).empty
    assert filter_available_news(news([]).iloc[0:0], DAYS, date(2026, 12, 2)).empty


def test_news_daily_features_thresholds_and_sign() -> None:
    n = news([("a", "2026-11-23 12:00", "second"), ("b", "2026-11-23 12:30", "second")])
    n.loc[1, "direction_brl"] = "fortalece_real"
    n.loc[1, "confidence"] = 0.6          # below 0.7: counts as relevant, not for direction
    f = news_daily_features(n, DAYS).set_index("date")
    row = f.loc[pd.Timestamp("2026-11-24")]
    assert row["news_n_relevant"] == 2 and row["news_dir_mean"] == 1.0 and row["news_share_weaken"] == 1.0
