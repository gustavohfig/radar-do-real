"""Unit tests for ingestion.bcb_focus (no network; in-memory DuckDB, tmp bronze dir)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from urllib.parse import unquote

import duckdb
import pytest

from ingestion import bcb_focus, bronze_upsert
from ingestion.bcb_focus import DATASETS, build_query, parse_record, parse_records
from ingestion.common import HttpResponse

CAMBIO = DATASETS["annual_cambio"]
SELIC_MEETING = DATASETS["selic_meeting"]


def rec(**over):
    base = {
        "Indicador": "Câmbio", "IndicadorDetalhe": None, "Data": "2026-11-19", "DataReferencia": "2026",
        "Media": 5.5, "Mediana": 5.45, "DesvioPadrao": 0.1, "Minimo": 5.2, "Maximo": 5.9,
        "numeroRespondentes": 101, "baseCalculo": 0,
    }
    base.update(over)
    return base


# ---- build_query -------------------------------------------------------------

def test_build_query_encodes_space_as_percent20_never_plus():
    q = build_query(CAMBIO, date(2026, 11, 5), skip=20000)
    assert "+" not in q
    assert " " not in q
    assert "%20eq%20" in q
    assert "%20and%20Data%20ge%20" in q


def test_build_query_accent_is_utf8_percent_encoded():
    q = build_query(CAMBIO, None, skip=0)
    assert "C%C3%A2mbio" in q
    assert unquote(q).count("Indicador eq 'Câmbio'") == 1


def test_build_query_params_and_no_since():
    q = unquote(build_query(CAMBIO, None, skip=0, top=10))
    assert "Data ge" not in q
    assert "$orderby=Data,DataReferencia,baseCalculo" in q
    assert "$top=10" in q and "$skip=0" in q and "$format=json" in q


def test_build_query_since_is_iso():
    assert "Data ge '2026-01-02'" in unquote(build_query(CAMBIO, date(2026, 1, 2), 0))


def test_selic_meeting_orders_by_reuniao():
    assert "$orderby=Data,Reuniao,baseCalculo" in unquote(build_query(SELIC_MEETING, None, 0))


# ---- parse_record ------------------------------------------------------------

def test_parse_record_types_and_null_detail():
    row = parse_record(CAMBIO, rec())
    assert row["date"] == date(2026, 11, 19)
    assert row["indicator_detail"] == ""
    assert row["reference"] == "2026"
    assert row["calc_base"] == 0
    assert row["median"] == 5.45 and row["respondents"] == 101
    assert json.loads(row["record_raw"]) == rec()
    assert "Câmbio" in row["record_raw"]  # ensure_ascii=False


def test_parse_record_nullable_history_fields():
    row = parse_record(CAMBIO, rec(Minimo=None, Maximo=None, numeroRespondentes=None))
    assert row["min"] is None and row["max"] is None and row["respondents"] is None


def test_parse_record_record_raw_is_canonical():
    a = parse_record(CAMBIO, rec())
    b = parse_record(CAMBIO, dict(reversed(list(rec().items()))))
    assert a["record_raw"] == b["record_raw"]


def test_parse_record_selic_meeting_reference():
    r = rec(Indicador="Selic", Reuniao="R8/2026")
    del r["DataReferencia"]
    assert parse_record(SELIC_MEETING, r)["reference"] == "R8/2026"


@pytest.mark.parametrize(
    "over, exc",
    [
        ({"Indicador": "IPCA"}, ValueError),
        ({"baseCalculo": "0"}, TypeError),
        ({"DataReferencia": ""}, ValueError),
        ({"Data": "19/11/2026"}, ValueError),
        ({"Mediana": float("nan")}, ValueError),
        ({"Media": "abc"}, ValueError),
    ],
)
def test_parse_record_rejects_bad_fields(over, exc):
    with pytest.raises(exc):
        parse_record(CAMBIO, rec(**over))


def test_parse_record_missing_key():
    r = rec()
    del r["baseCalculo"]
    with pytest.raises(KeyError):
        parse_record(CAMBIO, r)


def test_parse_records_error_has_context_and_same_type():
    with pytest.raises(ValueError, match=r"annual_cambio record #10001"):
        parse_records(CAMBIO, [rec(), rec(Data="bad")], skip=10000)


# ---- pagination (fetch_page mocked) ------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch):
    """tmp bronze dir under a fake project root, no sleeps, in-memory DB."""
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(bcb_focus, "BRONZE_DIR", tmp_path / "data" / "bronze")
    sleeps: list[float] = []
    monkeypatch.setattr(bcb_focus.time, "sleep", lambda s: sleeps.append(s))
    con = duckdb.connect()
    bcb_focus.ensure_table(con)
    yield con, tmp_path, sleeps
    con.close()


def page_records(n: int, offset: int) -> list[dict]:
    start = date(1970, 1, 1)
    return [rec(Data=(start + timedelta(days=offset + i)).isoformat()) for i in range(n)]


def install_pages(monkeypatch, sizes: list[int]) -> list[tuple]:
    calls: list[tuple] = []

    def fake_fetch(session, dataset, since, skip):
        idx = len(calls)
        calls.append((since, skip))
        records = page_records(sizes[idx], skip)
        body = {"@odata.context": "x", "value": records}
        return HttpResponse(200, "https://olinda/x", "application/json", "", parsed=body), records

    monkeypatch.setattr(bcb_focus, "fetch_page", fake_fetch)
    return calls


def bronze_files(tmp_path):
    return sorted((tmp_path / "data" / "bronze" / "bcb_focus").rglob("*.json"))


def test_paging_full_pages_then_empty(env, monkeypatch):
    con, tmp_path, sleeps = env
    calls = install_pages(monkeypatch, [10000, 10000, 0])
    stats = bcb_focus.ingest_dataset(con, None, CAMBIO)
    assert [s for _, s in calls] == [0, 10000, 20000]
    assert stats.pages == 3 and stats.fetched == 20000 and stats.duplicates == 0
    assert stats.counts.inserted == 20000
    files = bronze_files(tmp_path)
    assert len(files) == 2  # the empty terminator page writes no file
    assert files[0].name.endswith("_sincefull_skip0000000.json")
    assert files[1].name.endswith("_sincefull_skip0010000.json")
    meta = json.loads(files[1].read_text(encoding="utf-8"))["metadata"]
    assert meta["record_count"] == 10000 and meta["skip"] == 10000
    assert sleeps == [bcb_focus.REQUEST_PAUSE_S] * 2
    assert con.execute(f"SELECT count(*) FROM {bcb_focus.TABLE}").fetchall() == [(20000,)]


def test_paging_short_last_page_stops(env, monkeypatch):
    con, tmp_path, _ = env
    calls = install_pages(monkeypatch, [10000, 5])
    stats = bcb_focus.ingest_dataset(con, None, CAMBIO)
    assert len(calls) == 2 and stats.pages == 2 and stats.fetched == 10005
    assert len(bronze_files(tmp_path)) == 2


def test_first_page_empty_writes_one_file_no_rows(env, monkeypatch):
    con, tmp_path, _ = env
    install_pages(monkeypatch, [0])
    stats = bcb_focus.ingest_dataset(con, None, CAMBIO)
    assert stats.pages == 1 and stats.fetched == 0
    assert len(bronze_files(tmp_path)) == 1
    assert con.execute(f"SELECT count(*) FROM {bcb_focus.TABLE}").fetchall() == [(0,)]


def test_second_run_incremental_and_idempotent(env, monkeypatch):
    con, _, _ = env
    install_pages(monkeypatch, [3])
    bcb_focus.ingest_dataset(con, None, CAMBIO)
    calls = install_pages(monkeypatch, [3])
    stats = bcb_focus.ingest_dataset(con, None, CAMBIO)
    last = date(1970, 1, 3)
    assert calls[0][0] == last - timedelta(days=bcb_focus.DEFAULT_LOOKBACK_DAYS)
    assert stats.counts.unchanged == 3 and stats.counts.inserted == 0 and stats.counts.updated == 0
    assert con.execute(f"SELECT count(*) FROM {bcb_focus.TABLE}").fetchall() == [(3,)]


def test_since_is_per_endpoint(env, monkeypatch):
    """annual_cambio and monthly_cambio share the indicator; their watermarks must not mix."""
    con, _, _ = env
    install_pages(monkeypatch, [3])
    bcb_focus.ingest_dataset(con, None, CAMBIO)
    assert bcb_focus.resolve_since(con, DATASETS["monthly_cambio"], False, 14) is None
    assert bcb_focus.resolve_since(con, CAMBIO, True, 14) is None


def test_duplicates_in_page_are_counted(env, monkeypatch):
    con, _, _ = env

    def fake_fetch(session, dataset, since, skip):
        records = [rec(), rec(Mediana=5.5)]  # same key, last wins
        return HttpResponse(200, "u", "application/json", "", parsed={"value": records}), records

    monkeypatch.setattr(bcb_focus, "fetch_page", fake_fetch)
    stats = bcb_focus.ingest_dataset(con, None, CAMBIO)
    assert stats.fetched == 2 and stats.duplicates == 1 and stats.counts.inserted == 1
    assert con.execute(f"SELECT median FROM {bcb_focus.TABLE}").fetchall() == [(5.5,)]


def test_fetch_page_rejects_unexpected_payload(monkeypatch):
    monkeypatch.setattr(bcb_focus, "get_with_retry",
                        lambda *a, **k: HttpResponse(200, "u", "application/json", "", parsed={"x": 1}))
    with pytest.raises(RuntimeError, match="unexpected Olinda payload"):
        bcb_focus.fetch_page(None, CAMBIO, None, 0)


def test_fetch_page_url_uses_percent20(monkeypatch):
    seen = {}

    def fake_get(session, url, params, **kw):
        seen["url"], seen["params"] = url, params
        return HttpResponse(200, url, "application/json", "", parsed={"value": []})

    monkeypatch.setattr(bcb_focus, "get_with_retry", fake_get)
    bcb_focus.fetch_page(None, CAMBIO, date(2026, 1, 1), 0)
    assert seen["params"] == {}  # query is pre-encoded; requests must not re-encode it with '+'
    assert "+" not in seen["url"] and "%20" in seen["url"]


# ---- last_loaded_date (aggregate always returns one row) ---------------------------

def test_last_loaded_date_empty_then_max_per_dataset():
    con = duckdb.connect()
    try:
        # minimal stand-in table: only the columns the query touches
        con.execute(f"CREATE SCHEMA bronze; CREATE TABLE {bcb_focus.TABLE} (endpoint VARCHAR, indicator VARCHAR, date DATE)")
        assert bcb_focus.last_loaded_date(con, CAMBIO) is None
        con.execute(f"INSERT INTO {bcb_focus.TABLE} (endpoint, indicator, date) VALUES (?, ?, ?), (?, ?, ?)",
                    [CAMBIO.endpoint, CAMBIO.indicator, date(2026, 11, 20),
                     CAMBIO.endpoint, CAMBIO.indicator, date(2026, 11, 21)])
        assert bcb_focus.last_loaded_date(con, CAMBIO) == date(2026, 11, 21)
        assert bcb_focus.last_loaded_date(con, SELIC_MEETING) is None  # filtered per dataset
    finally:
        con.close()
