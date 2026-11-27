"""Unit tests for ingestion.yahoo (no network; yfinance mocked, in-memory DuckDB)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest
from yfinance.exceptions import YFPricesMissingError

from ingestion import bronze_upsert, yahoo
from ingestion.yahoo import frame_to_records, parse_record, resolve_start

TODAY = date(2026, 11, 26)


def hist(index: list[str], tz: str, closes: list[float], volume: list | None = None) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(index)).tz_localize(tz)
    n = len(index)
    return pd.DataFrame({
        "Open": closes, "High": [c + 1 for c in closes], "Low": [c - 1 for c in closes], "Close": closes,
        "Adj Close": closes, "Volume": volume if volume is not None else [0] * n,
    }, index=idx)


# ---- frame_to_records / parse_record -------------------------------------------

def test_frame_to_records_iso_offset_nan_and_volume_int():
    h = hist(["2026-03-27", "2026-03-30"], "Europe/London", [5.7, float("nan")], volume=[np.int64(0), np.int64(7)])
    recs = frame_to_records(h)
    assert recs[0]["ts"] == "2026-03-27T00:00:00+00:00"
    assert recs[1]["ts"] == "2026-03-30T00:00:00+01:00"  # BST
    assert recs[1]["close"] is None and recs[1]["open"] is None
    assert recs[1]["volume"] == 7 and isinstance(recs[1]["volume"], int)
    assert isinstance(recs[0]["close"], float)
    json.dumps(recs)  # serializable


def test_frame_to_records_missing_column_is_none():
    h = hist(["2026-11-26"], "America/New_York", [100.0]).drop(columns=["Adj Close"])
    assert frame_to_records(h)[0]["adj_close"] is None


def test_frame_to_records_empty():
    assert frame_to_records(hist([], "UTC", [])) == []


def test_parse_record_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="naive"):
        parse_record("X", {"ts": "2026-11-26T00:00:00", "close": 1.0}, "UTC", "USD")


def test_parse_record_date_local_in_exchange_tz_and_ts_utc():
    r = parse_record("USDBRL=X", {"ts": "2026-03-30T00:00:00+01:00", "open": 5.7, "high": 5.8, "low": 5.6,
                                  "close": 5.75, "adj_close": 5.75, "volume": 0}, "Europe/London", "BRL")
    assert r["date_local"] == date(2026, 3, 30)
    assert r["ts_utc"] == datetime(2026, 3, 29, 23, 0)  # UTC date differs from the exchange date
    assert r["ts_utc"].tzinfo is None
    assert r["exchange_tz"] == "Europe/London" and r["currency"] == "BRL"


def test_parse_record_bvsp_local_date():
    r = parse_record("^BVSP", {"ts": "2026-11-26T00:00:00-03:00", "close": 1.0}, "America/Sao_Paulo", "BRL")
    assert r["date_local"] == date(2026, 11, 26) and r["ts_utc"] == datetime(2026, 11, 26, 3, 0)


def test_parse_record_none_prices_and_inf_rejected():
    r = parse_record("X", {"ts": "2026-11-26T00:00:00+00:00"}, "UTC", None)
    assert all(r[c] is None for c in yahoo.PRICE_COLS)
    with pytest.raises(ValueError):
        parse_record("X", {"ts": "2026-11-26T00:00:00+00:00", "close": float("inf")}, "UTC", None)


def test_parse_record_raw_is_canonical():
    a = parse_record("X", {"ts": "2026-11-26T00:00:00+00:00", "close": 1.0, "open": 2.0}, "UTC", None)
    b = parse_record("X", {"open": 2.0, "close": 1.0, "ts": "2026-11-26T00:00:00+00:00"}, "UTC", None)
    assert a["record_raw"] == b["record_raw"]


# ---- resolve_start -------------------------------------------------------------

@pytest.fixture
def con():
    c = duckdb.connect()
    yahoo.ensure_tables(c)
    yield c
    c.close()


def insert_daily(con, d: date, ticker="EWZ"):
    con.execute("INSERT INTO bronze.yahoo (ticker, date, exchange_tz, record_raw, source_file, loaded_at) "
                "VALUES (?, ?, 'UTC', '{}', 'f', now())", [ticker, d])


def insert_intraday(con, d: date, ticker="USDBRL=X"):
    con.execute("INSERT INTO bronze.yahoo_intraday (ticker, interval, ts_utc, date_local, exchange_tz, record_raw, "
                "source_file, loaded_at) VALUES (?, '1h', ?, ?, 'UTC', '{}', 'f', now())",
                [ticker, datetime(d.year, d.month, d.day, 12), d])


def test_resolve_start_daily(con):
    assert resolve_start(con, "EWZ", "1d", TODAY, full=False) is None  # empty -> period=max
    insert_daily(con, date(2026, 11, 25))
    assert resolve_start(con, "EWZ", "1d", TODAY, full=False) == date(2026, 11, 15)
    assert resolve_start(con, "EWZ", "1d", TODAY, full=True) is None
    assert resolve_start(con, "^BVSP", "1d", TODAY, full=False) is None  # per ticker


def test_resolve_start_intraday_floor_and_lookback(con):
    floor = TODAY - timedelta(days=729)
    assert resolve_start(con, "USDBRL=X", "1h", TODAY, full=False) == floor
    insert_intraday(con, date(2020, 1, 1))  # older than the 730-day window
    assert resolve_start(con, "USDBRL=X", "1h", TODAY, full=False) == floor
    insert_intraday(con, date(2026, 11, 25))
    assert resolve_start(con, "USDBRL=X", "1h", TODAY, full=False) == date(2026, 11, 22)
    assert resolve_start(con, "USDBRL=X", "1h", TODAY, full=True) == floor
    assert (TODAY - floor).days < 730


# ---- fetch_history retry -------------------------------------------------------

class FakeTicker:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.history_metadata = {"exchangeTimezoneName": "UTC", "currency": "USD", "obj": object(),
                                 "validRanges": ["1d", "max"]}

    def history(self, **kw):
        self.kw = kw
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


@pytest.fixture
def sleeps(monkeypatch):
    s: list[float] = []
    monkeypatch.setattr(yahoo.time, "sleep", lambda x: s.append(x))
    return s


def patch_ticker(monkeypatch, outcomes):
    tickers: list[FakeTicker] = []

    def make(symbol):
        tickers.append(FakeTicker(outcomes))
        return tickers[-1]

    monkeypatch.setattr(yahoo.yf, "Ticker", make)
    return tickers


def test_fetch_history_prices_missing_not_retried(monkeypatch, sleeps):
    tk = patch_ticker(monkeypatch, [YFPricesMissingError("X", "", yahoo_reason="must be within the last 730 days")])
    with pytest.raises(RuntimeError, match="730 days"):
        yahoo.fetch_history("X", "1h", date(2020, 1, 1), TODAY)
    assert len(tk) == 1 and sleeps == []


def test_fetch_history_404_not_retried(monkeypatch, sleeps):
    patch_ticker(monkeypatch, [Exception("HTTP Error 404: Not Found")])
    with pytest.raises(RuntimeError):
        yahoo.fetch_history("NOPE", "1d", None, TODAY)
    assert sleeps == []


def test_fetch_history_transient_retried_then_ok(monkeypatch, sleeps):
    h = hist(["2026-11-26"], "UTC", [1.0])
    tk = patch_ticker(monkeypatch, [ConnectionError("reset"), h])
    out, meta = yahoo.fetch_history("X", "1d", date(2026, 11, 20), TODAY)
    assert out is h and len(sleeps) == 1
    assert tk[-1].kw["start"] == "2026-11-20" and tk[-1].kw["end"] == "2026-11-27"  # end inclusive
    assert tk[-1].kw["auto_adjust"] is False and tk[-1].kw["actions"] is False
    assert meta["history_metadata"] == {"exchangeTimezoneName": "UTC", "currency": "USD",
                                        "validRanges": ["1d", "max"]}  # non-JSON values dropped
    assert yahoo.yf.config.debug.hide_exceptions is False


def test_fetch_history_exhausts_attempts(monkeypatch, sleeps):
    patch_ticker(monkeypatch, [ConnectionError("x")] * yahoo.RETRY.attempts)
    with pytest.raises(RuntimeError, match="ConnectionError"):
        yahoo.fetch_history("X", "1d", None, TODAY)
    assert len(sleeps) == yahoo.RETRY.attempts - 1


def test_fetch_history_full_uses_period_max(monkeypatch, sleeps):
    tk = patch_ticker(monkeypatch, [hist(["2026-11-26"], "UTC", [1.0])])
    yahoo.fetch_history("X", "1d", None, TODAY)
    assert tk[-1].kw["period"] == "max" and "start" not in tk[-1].kw


# ---- ingest_ticker end to end -------------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch, con):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(yahoo, "BRONZE_DIR", tmp_path / "data" / "bronze")
    return con, tmp_path


def fake_fetch(monkeypatch, frames: list[pd.DataFrame], tz: str):
    calls = []

    def f(ticker, interval, start, end):
        calls.append((ticker, interval, start, end))
        return frames.pop(0), {"request": {}, "history_metadata": {"exchangeTimezoneName": tz, "currency": "BRL"}}

    monkeypatch.setattr(yahoo, "fetch_history", f)
    return calls


def test_ingest_daily_idempotent_and_partial_bar_update(env, monkeypatch):
    con, tmp_path = env
    h1 = hist(["2026-11-25", "2026-11-26"], "America/Sao_Paulo", [166685.0, 176799.0])
    h1.loc[h1.index[-1], ["Open", "High", "Low"]] = 0.0  # partial bar as seen on ^BVSP
    h2 = h1.copy()
    h3 = hist(["2026-11-25", "2026-11-26"], "America/Sao_Paulo", [166685.0, 167000.0])
    calls = fake_fetch(monkeypatch, [h1, h2, h3], "America/Sao_Paulo")
    s1 = yahoo.ingest_ticker(con, "^BVSP", "1d", TODAY)
    s2 = yahoo.ingest_ticker(con, "^BVSP", "1d", TODAY)
    s3 = yahoo.ingest_ticker(con, "^BVSP", "1d", TODAY)
    assert s1.counts.inserted == 2 and s2.counts.unchanged == 2
    assert (s3.counts.updated, s3.counts.unchanged) == (1, 1)
    assert calls[0][2] is None and calls[1][2] == date(2026, 11, 16)
    rows = con.execute("SELECT date, open, close, volume FROM bronze.yahoo ORDER BY date").fetchall()
    assert rows == [(date(2026, 11, 25), 166685.0, 166685.0, 0), (date(2026, 11, 26), 167000.0, 167000.0, 0)]
    assert len(list((tmp_path / "data" / "bronze" / "yahoo").rglob("*.json"))) == 3
    assert list((tmp_path / "data" / "bronze" / "yahoo").glob("interval=1d/ticker=IDX_BVSP/*.json"))


def test_ingest_intraday_keys_on_ts_utc(env, monkeypatch):
    con, _ = env
    h = hist(["2026-03-29 23:00", "2026-03-30 00:00", "2026-03-30 13:00"], "UTC", [5.7, 5.71, 5.72])
    h.index = h.index.tz_convert("Europe/London")
    fake_fetch(monkeypatch, [h, h.copy()], "Europe/London")
    s1 = yahoo.ingest_ticker(con, "USDBRL=X", "1h", TODAY)
    s2 = yahoo.ingest_ticker(con, "USDBRL=X", "1h", TODAY)
    assert s1.counts.inserted == 3 and s2.counts.unchanged == 3
    rows = con.execute("SELECT interval, ts_utc, date_local FROM bronze.yahoo_intraday ORDER BY ts_utc").fetchall()
    assert rows[0] == ("1h", datetime(2026, 3, 29, 23, 0), date(2026, 3, 30))  # BST: London date is the 30th
    assert {r[2] for r in rows} == {date(2026, 3, 30)}


def test_ingest_daily_duplicate_date_last_wins(env, monkeypatch):
    con, _ = env
    h = hist(["2026-11-26 00:00", "2026-11-26 15:00"], "America/Sao_Paulo", [1.0, 2.0])
    fake_fetch(monkeypatch, [h], "America/Sao_Paulo")
    s = yahoo.ingest_ticker(con, "^BVSP", "1d", TODAY)
    assert s.fetched == 2 and s.duplicates == 1 and s.counts.inserted == 1
    assert con.execute("SELECT close FROM bronze.yahoo").fetchall() == [(2.0,)]


def test_run_intraday_only_for_selected_tickers(monkeypatch, con):
    jobs = []
    monkeypatch.setattr(yahoo.time, "sleep", lambda s: None)
    monkeypatch.setattr(yahoo, "ingest_ticker", lambda c, t, i, today, full: jobs.append((t, i)))
    yahoo.run(con, ["EWZ"], today=TODAY)
    assert jobs == [("EWZ", "1d")]
    jobs.clear()
    yahoo.run(con, None, today=TODAY)
    assert jobs == [(t, "1d") for t in yahoo.DAILY_TICKERS] + [("USDBRL=X", "1h")]


# ---- http_status / structured 404 -----------------------------------------------------

def _requests_http_error(status: int):
    import requests

    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f"{status} Client Error", response=resp)


def _urllib_http_error(status: int):
    import io
    import urllib.error

    return urllib.error.HTTPError("https://x", status, "Not Found", {}, io.BytesIO(b""))


def test_http_status_from_requests_http_error():
    assert yahoo.http_status(_requests_http_error(404)) == 404
    assert yahoo.http_status(_requests_http_error(503)) == 503


def test_http_status_from_urllib_http_error():
    assert yahoo.http_status(_urllib_http_error(404)) == 404


@pytest.mark.parametrize("exc, expected", [
    (Exception("HTTP Error 404: Not Found"), 404),     # text fallback
    (Exception("HTTP Error 4040"), None),              # not a 3-digit status
    (Exception("HTTP Error 40"), None),
    (ConnectionError("connection reset"), None),
    (Exception("got 404 somewhere"), None),            # only the "HTTP Error NNN" form is parsed
])
def test_http_status_text_and_unrelated(exc, expected):
    assert yahoo.http_status(exc) == expected


def test_http_status_ignores_non_http_codes():
    import requests

    class CurlLike(Exception):
        code = 28  # curl timeout code, not an HTTP status

    class BoolStatus(Exception):
        status = True

    assert yahoo.http_status(CurlLike("timeout")) is None
    assert yahoo.http_status(BoolStatus("x")) is None
    assert yahoo.http_status(requests.HTTPError("no response")) is None  # response=None


def test_fetch_history_structured_404_not_retried(monkeypatch, sleeps):
    tk = patch_ticker(monkeypatch, [_requests_http_error(404)])
    with pytest.raises(RuntimeError, match="HTTPError"):
        yahoo.fetch_history("NOPE", "1d", None, TODAY)
    assert len(tk) == 1 and sleeps == []


def test_fetch_history_structured_urllib_404_not_retried(monkeypatch, sleeps):
    tk = patch_ticker(monkeypatch, [_urllib_http_error(404)])
    with pytest.raises(RuntimeError):
        yahoo.fetch_history("NOPE", "1d", None, TODAY)
    assert len(tk) == 1 and sleeps == []


def test_fetch_history_structured_500_is_retried(monkeypatch, sleeps):
    h = hist(["2026-11-26"], "UTC", [1.0])
    tk = patch_ticker(monkeypatch, [_requests_http_error(500), h])
    out, _ = yahoo.fetch_history("X", "1d", None, TODAY)
    assert out is h and len(tk) == 2 and len(sleeps) == 1


def test_hide_exceptions_set_at_import_not_per_call():
    import inspect

    assert yahoo.yf.config.debug.hide_exceptions is False
    assert "hide_exceptions" not in inspect.getsource(yahoo.fetch_history)


def test_run_today_defaults_to_today_br(monkeypatch):
    seen = []
    monkeypatch.setattr(yahoo, "today_br", lambda: date(2026, 11, 26))
    monkeypatch.setattr(yahoo, "ingest_ticker",
                        lambda c, ticker, interval, today, full: seen.append((ticker, interval, today)))
    c = duckdb.connect()
    try:
        yahoo.run(c, tickers=["EWZ"], intraday=False)
        assert seen == [("EWZ", "1d", date(2026, 11, 26))]
        seen.clear()
        yahoo.run(c, tickers=["EWZ"], intraday=False, today=date(2026, 1, 2))  # explicit wins
        assert seen == [("EWZ", "1d", date(2026, 1, 2))]
    finally:
        c.close()
