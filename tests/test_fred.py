"""Unit tests for ingestion.fred (no network; fake session, in-memory DuckDB)."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import duckdb
import pytest

from ingestion import bronze_upsert, common, fred
from ingestion.common import HttpError
from ingestion.fred import parse_record, parse_records

SECRET = "abcdef0123456789secretkey0000000"


class FakeSession:
    """Returns canned responses in order; echoes the secret in the URL like requests does."""

    def __init__(self, bodies: list) -> None:
        self.bodies = list(bodies)
        self.params: list[dict] = []

    def get(self, url, params=None, timeout=None):
        self.params.append(dict(params or {}))
        status, body = self.bodies.pop(0)
        full = f"{url}?series_id={params['series_id']}&api_key={params['api_key']}&file_type=json"
        return SimpleNamespace(status_code=status, text=json.dumps(body),
                               headers={"Content-Type": "application/json"}, url=full)


def obs(d: str, v: str, rt: str = "2026-11-26") -> dict:
    return {"realtime_start": rt, "realtime_end": rt, "date": d, "value": v}


def body(observations: list, count: int | None = None) -> dict:
    return {"count": len(observations) if count is None else count, "observations": observations,
            "limit": 100000, "offset": 0}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    monkeypatch.setattr(fred.time, "sleep", lambda s: None)


# ---- parse_record ------------------------------------------------------------

def test_dot_is_missing_value_kept():
    row = parse_record("DGS10", obs("2026-11-27", "."))
    assert row["value"] is None and row["value_raw"] == "."
    assert row["date"] == date(2026, 11, 27) and row["realtime_start"] == date(2026, 11, 26)


def test_numeric_string():
    assert parse_record("DGS10", obs("2026-11-24", "4.12"))["value"] == 4.12


@pytest.mark.parametrize("v, exc", [("abc", ValueError), ("", ValueError), ("inf", ValueError),
                                    ("nan", ValueError), (4.12, TypeError), (None, TypeError)])
def test_bad_values(v, exc):
    with pytest.raises(exc):
        parse_record("DGS10", obs("2026-11-24", v))


def test_missing_field_and_bad_date():
    with pytest.raises(KeyError):
        parse_record("DGS10", {"date": "2026-11-24", "value": "1"})
    with pytest.raises(ValueError):
        parse_record("DGS10", obs("24/11/2026", "1"))


def test_parse_records_context():
    with pytest.raises(TypeError, match=r"DGS10 record #1"):
        parse_records("DGS10", [obs("2026-11-24", "1"), obs("2026-11-25", 1.0)])


# ---- fetch_series ------------------------------------------------------------

def test_fetch_series_redacts_key_in_url():
    s = FakeSession([(200, body([obs("2026-11-24", "1")]))])
    resp, records = fred.fetch_series(s, SECRET, "DGS10", date(2026, 11, 1), date(2026, 11, 26))
    assert "api_key=***" in resp.url and SECRET not in resp.url
    assert s.params[0]["api_key"] == SECRET
    assert s.params[0]["observation_start"] == "2026-11-01" and s.params[0]["observation_end"] == "2026-11-26"
    assert len(records) == 1


def test_fetch_series_truncated_result_raises_without_key():
    s = FakeSession([(200, body([obs("2026-11-24", "1")], count=5))])
    with pytest.raises(RuntimeError, match="paging needed") as ei:
        fred.fetch_series(s, SECRET, "DGS10", date(2026, 11, 1), date(2026, 11, 26))
    assert SECRET not in str(ei.value)


def test_fetch_series_unexpected_payload():
    s = FakeSession([(200, {"error_code": 1})])
    with pytest.raises(RuntimeError, match="unexpected FRED payload"):
        fred.fetch_series(s, SECRET, "DGS10", date(2026, 11, 1), date(2026, 11, 26))


def test_fetch_series_http_400_message_has_no_key():
    s = FakeSession([(400, {"error_code": 400, "error_message": "Bad Request.  The series does not exist."})])
    with pytest.raises(HttpError) as ei:
        fred.fetch_series(s, SECRET, "NOPE", date(2026, 11, 1), date(2026, 11, 26))
    assert SECRET not in str(ei.value) and "api_key=***" in str(ei.value)


def test_load_api_key_missing(monkeypatch):
    monkeypatch.setattr(fred, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FRED_API_KEY is not set"):
        fred.load_api_key()


def test_load_api_key_strips(monkeypatch):
    monkeypatch.setattr(fred, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("FRED_API_KEY", f"  {SECRET}\n")
    assert fred.load_api_key() == SECRET


# ---- ingest_series end to end --------------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fred, "BRONZE_DIR", tmp_path / "data" / "bronze")
    con = duckdb.connect()
    fred.ensure_table(con)
    yield con, tmp_path
    con.close()


def test_ingest_series_missing_kept_idempotent_and_no_key_on_disk(env, caplog):
    con, tmp_path = env
    data = [obs("2026-11-21", "4.10"), obs("2026-11-24", "."), obs("2026-11-25", "4.12")]
    s = FakeSession([(200, body(data)), (200, body(data)), (200, body([obs("2026-11-25", "4.20", "2026-11-27")]))])
    with caplog.at_level("DEBUG"):
        st1 = fred.ingest_series(con, s, SECRET, "DGS10", date(2026, 11, 1), date(2026, 11, 26))
        st2 = fred.ingest_series(con, s, SECRET, "DGS10", None, date(2026, 11, 26))
        st3 = fred.ingest_series(con, s, SECRET, "DGS10", None, date(2026, 11, 27))
    assert (st1.fetched, st1.missing, st1.counts.inserted) == (3, 1, 3)
    assert st2.counts.unchanged == 3 and st2.counts.inserted == 0
    assert s.params[1]["observation_start"] == "2026-10-26"  # last (25/11) - 30 days
    assert st3.counts.updated == 1  # revision of value_raw
    rows = con.execute("SELECT date, value, value_raw, realtime_start FROM bronze.fred ORDER BY date").fetchall()
    assert rows == [(date(2026, 11, 21), 4.10, "4.10", date(2026, 11, 26)),
                    (date(2026, 11, 24), None, ".", date(2026, 11, 26)),
                    (date(2026, 11, 25), 4.20, "4.20", date(2026, 11, 27))]
    files = list((tmp_path / "data" / "bronze" / "fred").rglob("*.json"))
    assert len(files) == 3
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert SECRET not in text and "api_key=***" in text
    assert SECRET not in caplog.text
    srcs = con.execute("SELECT DISTINCT source_file FROM bronze.fred").fetchall()
    assert all(SECRET not in s_[0] for s_ in srcs)


def test_resolve_start_empty_and_explicit(env):
    con, _ = env
    assert fred.resolve_start(con, "DGS10", None, 30) == fred.DEFAULT_HISTORY_START
    assert fred.resolve_start(con, "DGS10", date(2020, 1, 1), 30) == date(2020, 1, 1)


# ---- end default: Brazilian calendar date --------------------------------------------

def test_run_end_defaults_to_today_br(monkeypatch):
    seen = []
    monkeypatch.setattr(fred, "today_br", lambda: date(2026, 11, 26))
    monkeypatch.setattr(fred, "load_api_key", lambda: SECRET)
    monkeypatch.setattr(fred, "ingest_series",
                        lambda con, session, key, sid, start, end, lb: seen.append((sid, end)))
    con = duckdb.connect()
    try:
        fred.run(con, ["DGS10", "DFF"])
        assert seen == [("DGS10", date(2026, 11, 26)), ("DFF", date(2026, 11, 26))]
        seen.clear()
        fred.run(con, ["DGS10"], end=date(2026, 1, 2))  # explicit end wins
        assert seen == [("DGS10", date(2026, 1, 2))]
    finally:
        con.close()
