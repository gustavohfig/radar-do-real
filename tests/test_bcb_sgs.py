"""Unit tests for ingestion.bcb_sgs (no network; in-memory DuckDB)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import duckdb
import pytest

from ingestion import bcb_sgs
from ingestion.bcb_sgs import (
    Window,
    build_frame,
    fetch_window,
    load_frame,
    parse_records,
    resolve_start,
    split_windows,
    upsert,
)
from ingestion.common import PROJECT_ROOT, HttpResponse

RUN_TS = datetime(2026, 11, 27, 1, 0, tzinfo=timezone.utc)
FAKE_PATH = PROJECT_ROOT / "data" / "bronze" / "bcb_sgs" / "serie=1" / "fake.json"


def ten_year_limit(start: date) -> date:
    """Last date the API accepts for a window starting at `start` (start + 10y, inclusive)."""
    try:
        return start.replace(year=start.year + 10)
    except ValueError:  # 29-Feb
        return date(start.year + 10, 2, 28)


# ---- split_windows ----------------------------------------------------------

def test_split_start_after_end_is_empty():
    assert split_windows(date(2020, 1, 2), date(2020, 1, 1)) == []


def test_split_single_day():
    assert split_windows(date(2020, 1, 1), date(2020, 1, 1)) == [Window(date(2020, 1, 1), date(2020, 1, 1))]


def test_split_ten_years_minus_one_day_is_one_window():
    assert split_windows(date(2016, 1, 1), date(2025, 12, 31)) == [Window(date(2016, 1, 1), date(2025, 12, 31))]


def test_split_ten_years_inclusive_boundary_splits():
    w = split_windows(date(2016, 1, 1), date(2026, 1, 1))
    assert w == [Window(date(2016, 1, 1), date(2025, 12, 31)), Window(date(2026, 1, 1), date(2026, 1, 1))]


def test_split_leap_day_start():
    w = split_windows(date(2016, 2, 29), date(2030, 1, 1))
    assert w[0] == Window(date(2016, 2, 29), date(2026, 2, 27))
    assert w[1].start == date(2026, 2, 28)


@pytest.mark.parametrize("start,end", [
    (date(1980, 1, 1), date(2026, 11, 26)),
    (date(1984, 2, 29), date(2026, 2, 28)),
    (date(2000, 2, 29), date(2000, 3, 1)),
    (date(1996, 2, 29), date(2016, 2, 29)),
])
def test_split_contiguous_no_gap_no_overlap_and_within_limit(start, end):
    w = split_windows(start, end)
    assert w[0].start == start and w[-1].end == end
    for a, b in zip(w, w[1:]):
        assert b.start == a.end + timedelta(days=1)
    for x in w:
        assert x.start <= x.end <= ten_year_limit(x.start)


def test_build_params_format():
    p = bcb_sgs.build_params(Window(date(2026, 1, 2), date(2026, 11, 26)))
    assert p == {"formato": "json", "dataInicial": "02/01/2026", "dataFinal": "26/11/2026"}


# ---- parse_records ----------------------------------------------------------

def test_parse_ok():
    rows = parse_records(1, [{"data": "26/11/2026", "valor": "5.7446"}, {"data": "29/02/2024", "valor": "4.9"}])
    assert rows == [(1, date(2026, 11, 26), 5.7446, "5.7446"), (1, date(2024, 2, 29), 4.9, "4.9")]


def test_parse_empty():
    assert parse_records(1, []) == []


@pytest.mark.parametrize("rec", [
    {"data": "2026-11-26", "valor": "5.7"},
    {"data": "31/02/2026", "valor": "5.7"},
    {"data": "29/02/2025", "valor": "5.7"},
    {"data": "26/11/2026", "valor": ""},
    {"data": "26/11/2026", "valor": "5,7446"},
    {"data": "26/11/2026", "valor": "abc"},
])
def test_parse_invalid_raises(rec):
    with pytest.raises(ValueError):
        parse_records(1, [rec])


def test_parse_missing_key_raises():
    with pytest.raises(KeyError):
        parse_records(1, [{"data": "26/11/2026"}])


@pytest.mark.xfail(reason="parse_records accepts 'NaN'/'inf' as valid floats (reported as sugestão)", strict=True)
@pytest.mark.parametrize("raw", ["NaN", "inf"])
def test_parse_rejects_non_finite(raw):
    with pytest.raises(ValueError):
        parse_records(1, [{"data": "26/11/2026", "valor": raw}])


# ---- fetch_window -----------------------------------------------------------

def _fake_get(monkeypatch, status: int, text: str):
    def fake(session, url, params, **kw):
        assert kw["ok_status"] == frozenset({200, 404})
        return HttpResponse(status, url, "application/json", text)
    monkeypatch.setattr(bcb_sgs, "get_with_retry", fake)


W = Window(date(2026, 11, 21), date(2026, 11, 22))


def test_fetch_404_not_found_is_empty(monkeypatch):
    _fake_get(monkeypatch, 404, '{"erro": {"statusCode": 404, "detail": "Value(s) not found"}}')
    resp, recs = fetch_window(None, 1, W)
    assert recs == [] and resp.status == 404


def test_fetch_other_404_raises(monkeypatch):
    _fake_get(monkeypatch, 404, '{"erro": {"statusCode": 404, "detail": "Serie inexistente"}}')
    with pytest.raises(RuntimeError, match="unexpected 404"):
        fetch_window(None, 999999, W)


def test_fetch_200_list(monkeypatch):
    _fake_get(monkeypatch, 200, '[{"data": "24/11/2026", "valor": "5.70"}]')
    assert fetch_window(None, 1, W)[1] == [{"data": "24/11/2026", "valor": "5.70"}]


def test_fetch_200_non_list_raises(monkeypatch):
    _fake_get(monkeypatch, 200, '{"foo": 1}')
    with pytest.raises(RuntimeError, match="unexpected payload"):
        fetch_window(None, 1, W)


# ---- upsert / idempotency ---------------------------------------------------

@pytest.fixture
def con():
    c = duckdb.connect(":memory:")
    bcb_sgs.ensure_table(c)
    yield c
    c.close()


def frame(rows, path=FAKE_PATH, ts=RUN_TS):
    return build_frame(path, parse_records(1, rows), ts)


BASE = [{"data": "24/11/2026", "valor": "5.7000"}, {"data": "25/11/2026", "valor": "5.7100"}]


def count(c) -> int:
    return c.execute("SELECT count(*) FROM bronze.bcb_sgs").fetchone()[0]


def test_upsert_insert_then_rerun_is_noop(con):
    assert load_frame(con, frame(BASE)) == (2, 0, 0)
    assert load_frame(con, frame(BASE)) == (0, 0, 2)
    assert count(con) == 2


def test_upsert_detects_revision_and_new_rows(con):
    load_frame(con, frame(BASE))
    later = datetime(2026, 11, 28, tzinfo=timezone.utc)
    revised = frame([
        {"data": "24/11/2026", "valor": "5.7000"},
        {"data": "25/11/2026", "valor": "5.7200"},
        {"data": "26/11/2026", "valor": "5.7300"},
    ], FAKE_PATH.with_name("second.json"), later)
    assert load_frame(con, revised) == (1, 1, 1)
    rows = {r[0].day: r[1:] for r in con.execute(
        "SELECT date, value, value_raw, source_file, loaded_at FROM bronze.bcb_sgs").fetchall()}
    assert rows[25][:2] == (5.72, "5.7200")
    assert rows[25][2].endswith("second.json") and rows[25][3] == later.replace(tzinfo=None)
    assert rows[24][2].endswith("fake.json") and rows[24][3] == RUN_TS.replace(tzinfo=None)
    assert count(con) == 3


def test_upsert_value_raw_formatting_change_counts_as_update(con):
    load_frame(con, frame([{"data": "24/11/2026", "valor": "5.7000"}]))
    assert load_frame(con, frame([{"data": "24/11/2026", "valor": "5.70"}])) == (0, 1, 0)


def test_duplicate_in_same_batch_is_deduped_last_wins(con):
    f = frame(BASE + [{"data": "25/11/2026", "valor": "5.9999"}])
    assert len(f) == 2
    assert load_frame(con, f) == (2, 0, 0)
    assert con.execute("SELECT value_raw FROM bronze.bcb_sgs WHERE date = DATE '2026-11-25'").fetchone()[0] == "5.9999"


def test_empty_frame(con):
    assert upsert(con, frame([])) == (0, 0, 0)


def test_primary_key_enforced(con):
    load_frame(con, frame(BASE))
    with pytest.raises(duckdb.ConstraintException):
        con.execute("INSERT INTO bronze.bcb_sgs VALUES (1, DATE '2026-11-24', 1, '1', 'x', now()::TIMESTAMP)")


def test_load_frame_rolls_back_on_error(con, monkeypatch):
    def boom(c, f):
        c.execute("INSERT INTO bronze.bcb_sgs VALUES (1, DATE '2000-01-03', 1, '1', 'x', now()::TIMESTAMP)")
        raise RuntimeError("boom")
    monkeypatch.setattr(bcb_sgs, "upsert", boom)
    with pytest.raises(RuntimeError):
        load_frame(con, frame(BASE))
    assert count(con) == 0


def test_build_frame_lineage_and_naive_utc():
    f = frame(BASE)
    assert set(f["source_file"]) == {"data/bronze/bcb_sgs/serie=1/fake.json"}
    assert f["loaded_at"].iloc[0] == RUN_TS.replace(tzinfo=None)


# ---- incremental ------------------------------------------------------------

def test_resolve_start_empty_table_full_history(con):
    assert resolve_start(con, 1, None, 7) == bcb_sgs.DEFAULT_HISTORY_START


def test_resolve_start_last_minus_lookback(con):
    load_frame(con, frame(BASE))
    assert resolve_start(con, 1, None, 7) == date(2026, 11, 18)
    assert resolve_start(con, 10813, None, 7) == bcb_sgs.DEFAULT_HISTORY_START  # per series


def test_resolve_start_explicit_wins(con):
    load_frame(con, frame(BASE))
    assert resolve_start(con, 1, date(2020, 1, 1), 7) == date(2020, 1, 1)


# ---- end-to-end without network ---------------------------------------------

def test_ingest_series_twice_is_idempotent(con, monkeypatch, tmp_path):
    payload = [{"data": "24/11/2026", "valor": "5.7000"}, {"data": "25/11/2026", "valor": "5.7100"}]

    def fake_fetch(session, code, window):
        recs = [r for r in payload
                if window.start <= datetime.strptime(r["data"], "%d/%m/%Y").date() <= window.end]
        body = recs if recs else {"erro": {"detail": "Value(s) not found"}}
        return HttpResponse(200 if recs else 404, "https://x", "application/json", json.dumps(body)), recs

    monkeypatch.setattr(bcb_sgs, "fetch_window", fake_fetch)
    monkeypatch.setattr(bcb_sgs, "BRONZE_DIR", tmp_path / "data" / "bronze")
    monkeypatch.setattr(bcb_sgs, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(bcb_sgs.time, "sleep", lambda s: None)

    s1 = bcb_sgs.ingest_series(con, None, 1, date(2026, 11, 20), date(2026, 11, 26))
    s2 = bcb_sgs.ingest_series(con, None, 1, None, date(2026, 11, 26))  # incremental: 2026-11-18..
    assert (s1.inserted, s1.updated) == (2, 0)
    assert (s2.inserted, s2.updated, s2.unchanged) == (0, 0, 2)
    assert count(con) == 2
    files = list((tmp_path / "data" / "bronze").rglob("*.json"))
    assert len(files) == 2  # one immutable file per run/window, none overwritten
