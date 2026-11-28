"""Unit tests for ingestion.fred_first_release (no network: fake session, temp DuckDB and bronze dir)."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import duckdb
import pytest

from ingestion import bronze_upsert, common
from ingestion import fred_first_release as ffr

SECRET = "abcdef0123456789secretkey0000000"


class FakeSession:
    """Answers ALFRED-like requests from a dict {series_id: [(obs_date, first_release, value), ...]}.

    The observations endpoint filters by observation window and drops rows whose first release is after the
    request's realtime_end (like ALFRED). Failing series raise an HTTP 400. The URL echoes the key, as requests
    does, so the redaction is exercised."""

    def __init__(self, data: dict[str, list[tuple[str, str, str]]], first_vintage: dict[str, str] | None = None,
                 fail: set[str] | None = None) -> None:
        self.data = data
        self.first_vintage = first_vintage or {}
        self.fail = fail or set()
        self.calls: list[dict] = []

    def get(self, url, params=None, timeout=None):
        params = dict(params or {})
        self.calls.append(params)
        full = f"{url}?series_id={params['series_id']}&api_key={params['api_key']}&file_type=json"
        sid = params["series_id"]
        if sid in self.fail:
            return SimpleNamespace(status_code=400, text=json.dumps({"error_message": "Bad Request"}),
                                   headers={"Content-Type": "application/json"}, url=full)
        if url == ffr.VINTAGES_URL:
            payload = {"vintage_dates": [self.first_vintage.get(sid, "2011-04-13")]}
        else:
            rt_end = params["realtime_end"]
            rows = [r for r in self.data.get(sid, [])
                    if params["observation_start"] <= r[0] <= params["observation_end"]
                    and r[1] >= params["realtime_start"] and (rt_end == ffr.LATEST_REALTIME or r[1] <= rt_end)]
            obs = [{"realtime_start": max(r[1], params["realtime_start"]), "realtime_end": "9999-12-31",
                    "date": r[0], "value": r[2]} for r in rows]
            payload = {"count": len(obs), "observations": obs}
        return SimpleNamespace(status_code=200, text=json.dumps(payload),
                               headers={"Content-Type": "application/json"}, url=full)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    monkeypatch.setattr(ffr.time, "sleep", lambda s: None)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ffr, "BRONZE_DIR", tmp_path / "data" / "bronze")
    monkeypatch.setattr(ffr, "today_br", lambda: date(2026, 11, 27))
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    ffr.ensure_table(con)
    yield con, tmp_path
    con.close()


def rows(con) -> list[tuple]:
    return con.execute(f"select series_id, obs_date, first_release_date, value, value_raw, source_file "
                       f"from {ffr.TABLE} order by 1, 2").fetchall()


# ---- year_windows ----------------------------------------------------------------------------------------

def test_year_windows_bounds_and_latest_realtime():
    w = ffr.year_windows(date(2024, 11, 10), date(2026, 11, 27), today=date(2026, 11, 27))
    assert [(x.obs_start, x.obs_end) for x in w] == [
        (date(2024, 11, 10), date(2024, 12, 31)), (date(2025, 1, 1), date(2025, 12, 31)),
        (date(2026, 1, 1), date(2026, 11, 27))]
    assert [x.realtime_start for x in w] == [date(2024, 1, 1), date(2025, 1, 1), date(2026, 1, 1)]
    # (Y+1)-01-31 in the past -> that date; in the future -> 9999-12-31 (ALFRED rejects a future realtime_end)
    assert [x.realtime_end for x in w] == ["2025-01-31", "2026-01-31", ffr.LATEST_REALTIME]


def test_year_windows_january_boundary():
    """On 2027-01-31 the 2026 window may already end on 2027-01-31; one day earlier it must be 9999."""
    assert ffr.year_windows(date(2026, 12, 1), date(2026, 12, 31), date(2027, 1, 31))[0].realtime_end == "2027-01-31"
    assert ffr.year_windows(date(2026, 12, 1), date(2026, 12, 31), date(2027, 1, 30))[0].realtime_end == "9999-12-31"


def test_year_windows_single_day():
    w = ffr.year_windows(date(2026, 11, 27), date(2026, 11, 27), date(2026, 11, 27))
    assert len(w) == 1 and w[0].obs_start == w[0].obs_end == date(2026, 11, 27)


# ---- parse_records ---------------------------------------------------------------------------------------

def test_parse_records_dot_and_types():
    out = ffr.parse_records("DGS10", [
        {"date": "2026-11-26", "realtime_start": "2026-11-27", "value": "."},
        {"date": "2026-11-25", "realtime_start": "2026-11-26", "value": "4.12"},
    ])
    assert out[0]["value"] is None and out[0]["value_raw"] == "."
    assert out[1] == {"series_id": "DGS10", "obs_date": date(2026, 11, 25),
                      "first_release_date": date(2026, 11, 26), "value": 4.12, "value_raw": "4.12"}


@pytest.mark.parametrize("rec, exc", [
    ({"date": "2026-11-25", "value": "1"}, KeyError),
    ({"date": "25/11/2026", "realtime_start": "2026-11-26", "value": "1"}, ValueError),
    ({"date": "2026-11-25", "realtime_start": "2026-11-26", "value": 1.0}, TypeError),
    ({"date": "2026-11-25", "realtime_start": "2026-11-26", "value": "abc"}, ValueError),
])
def test_parse_records_bad_record_has_context(rec, exc):
    with pytest.raises(exc, match=r"DGS10 record #0"):
        ffr.parse_records("DGS10", [rec])


# ---- ingest_series: insert-only, idempotent, incremental -------------------------------------------------

BRENT = [("2026-11-16", "2026-11-18", "80.1"), ("2026-11-17", "2026-11-18", "80.5"),
         ("2026-11-23", "2026-11-25", "81.0"), ("2026-11-24", "2026-11-25", ".")]


def test_full_load_then_rerun_is_idempotent(env):
    con, tmp = env
    session = FakeSession({"DCOILBRENTEU": BRENT}, first_vintage={"DCOILBRENTEU": "2026-01-14"})
    s1 = ffr.ingest_series(con, session, SECRET, "DCOILBRENTEU", date(2026, 11, 27), full=True)
    assert (s1.fetched, s1.inserted, s1.already_present) == (4, 4, 0)
    first = rows(con)
    assert first[3][3] is None and first[3][4] == "."
    s2 = ffr.ingest_series(con, session, SECRET, "DCOILBRENTEU", date(2026, 11, 27))
    assert (s2.inserted, s2.already_present) == (0, 4)
    assert rows(con) == first  # source_file of the first insert is kept: nothing is updated


def test_existing_row_is_never_overwritten(env):
    """A re-read with a DIFFERENT first release (ALFRED revision, bad window) must not move the date."""
    con, _ = env
    ffr.ingest_series(con, FakeSession({"DGS10": [("2026-11-24", "2026-11-25", "4.1")]},
                                       {"DGS10": "2026-01-02"}), SECRET, "DGS10", date(2026, 11, 27), full=True)
    ffr.ingest_series(con, FakeSession({"DGS10": [("2026-11-24", "2026-11-20", "9.9")]},
                                       {"DGS10": "2026-01-02"}), SECRET, "DGS10", date(2026, 11, 27), full=True)
    assert rows(con)[0][1:5] == (date(2026, 11, 24), date(2026, 11, 25), 4.1, "4.1")


def test_incremental_start_is_last_obs_minus_lookback(env):
    con, _ = env
    session = FakeSession({"DFF": [("2026-11-20", "2026-11-23", "3.9")]}, {"DFF": "2005-07-06"})
    ffr.ingest_series(con, session, SECRET, "DFF", date(2026, 11, 27), full=True)
    session.calls.clear()
    ffr.ingest_series(con, session, SECRET, "DFF", date(2026, 11, 27), lookback_days=30)
    obs_calls = [c for c in session.calls if "output_type" in c]
    assert [c["observation_start"] for c in obs_calls] == ["2026-10-21"]
    assert not [c for c in session.calls if "output_type" not in c]  # no vintagedates call when incremental
    assert obs_calls[0]["output_type"] == ffr.OUTPUT_TYPE_INITIAL_RELEASE


def test_first_load_starts_in_the_first_vintage_year(env):
    con, _ = env
    session = FakeSession({"VIXCLS": []}, {"VIXCLS": "2024-11-23"})
    stats = ffr.ingest_series(con, session, SECRET, "VIXCLS", date(2026, 11, 27))
    obs_calls = [c for c in session.calls if "output_type" in c]
    assert [c["observation_start"] for c in obs_calls] == ["2024-01-01", "2025-01-01", "2026-01-01"]
    assert stats.windows == 3 and stats.inserted == 0


def test_observation_published_later_is_picked_up_by_next_run(env):
    """Not yet in ALFRED on run 1 -> inserted on run 2 with its real first-release date."""
    con, _ = env
    data = {"DGS2": [("2026-11-24", "2026-11-25", "3.5")]}
    session = FakeSession(data, {"DGS2": "2005-07-06"})
    ffr.ingest_series(con, session, SECRET, "DGS2", date(2026, 11, 27), full=True)
    data["DGS2"].append(("2026-11-25", "2026-11-27", "3.6"))
    ffr.ingest_series(con, session, SECRET, "DGS2", date(2026, 11, 27))
    assert [r[1:3] for r in rows(con)] == [(date(2026, 11, 24), date(2026, 11, 25)),
                                           (date(2026, 11, 25), date(2026, 11, 27))]


def test_duplicate_keys_in_one_response_are_dropped(env):
    con, _ = env
    session = FakeSession({"DGS10": [("2026-11-24", "2026-11-25", "4.1"), ("2026-11-24", "2026-11-25", "4.1")]},
                          {"DGS10": "2026-01-02"})
    stats = ffr.ingest_series(con, session, SECRET, "DGS10", date(2026, 11, 27), full=True)
    assert (stats.fetched, stats.duplicates, stats.inserted) == (2, 1, 1)


def test_truncated_response_fails_the_window(env):
    con, _ = env

    class Truncated(FakeSession):
        def get(self, url, params=None, timeout=None):
            resp = super().get(url, params, timeout)
            if url == ffr.OBS_URL:
                body = json.loads(resp.text)
                body["count"] = body["count"] + 5
                resp.text = json.dumps(body)
            return resp

    with pytest.raises(RuntimeError, match="observations but only"):
        ffr.ingest_series(con, Truncated({"DGS10": BRENT}, {"DGS10": "2026-01-02"}), SECRET, "DGS10",
                          date(2026, 11, 27), full=True)
    assert rows(con) == []


# ---- secrets ---------------------------------------------------------------------------------------------

def test_key_never_reaches_bronze_json_db_or_logs(env, caplog):
    con, tmp = env
    caplog.set_level("DEBUG")
    ffr.ingest_series(con, FakeSession({"DCOILBRENTEU": BRENT}, {"DCOILBRENTEU": "2026-01-14"}), SECRET,
                      "DCOILBRENTEU", date(2026, 11, 27), full=True)
    files = list((tmp / "data" / "bronze" / ffr.SOURCE).rglob("*.json"))
    assert files
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert SECRET not in text
        meta = json.loads(text)["metadata"]
        assert parse_qs(urlsplit(meta["url"]).query)["api_key"] == ["***"]
        assert meta["output_type"] == "4"
    assert SECRET not in json.dumps(rows(con), default=str)
    assert SECRET not in caplog.text


def test_http_error_message_is_redacted(env):
    con, _ = env
    with pytest.raises(common.HttpError) as exc:
        ffr.ingest_series(con, FakeSession({}, fail={"DGS10"}), SECRET, "DGS10", date(2026, 11, 27), full=True)
    assert SECRET not in str(exc.value) and "api_key=***" in str(exc.value)


# ---- run(): one failing series ----------------------------------------------------------------------------

def test_one_failing_series_does_not_stop_the_others(env, monkeypatch):
    """A failing series raises SeriesFailed at the END, after the other series were loaded."""
    con, _ = env
    session = FakeSession({"DGS10": [("2026-11-24", "2026-11-25", "4.1")]}, {"DGS10": "2026-01-02"},
                          fail={"DCOILBRENTEU"})
    monkeypatch.setattr(ffr, "load_api_key", lambda: SECRET)
    monkeypatch.setattr(ffr, "make_session", lambda: session)
    with pytest.raises(ffr.SeriesFailed, match="DCOILBRENTEU") as exc:
        ffr.run(con, ["DCOILBRENTEU", "DGS10"], end=date(2026, 11, 27), full=True)
    assert SECRET not in str(exc.value)
    assert [r[0] for r in rows(con)] == ["DGS10"]


def test_main_returns_1_when_a_series_fails(env, monkeypatch, tmp_path):
    con, _ = env
    con.close()
    session = FakeSession({}, fail={"DGS10"})
    monkeypatch.setattr(ffr, "load_api_key", lambda: SECRET)
    monkeypatch.setattr(ffr, "make_session", lambda: session)
    assert ffr.main(["--series", "DGS10", "--db", str(tmp_path / "t.duckdb")]) == 1


def test_series_catalog_covers_every_fred_series_of_silver():
    """DEXBZUS joined the ALFRED catalog: every FRED series read by silver.fred has first-release dates."""
    assert set(ffr.SERIES) == {"DCOILBRENTEU", "DGS10", "DGS2", "DFF", "VIXCLS", "DTWEXBGS", "DEXBZUS"}
    assert len(ffr.SERIES) == len(set(ffr.SERIES))
