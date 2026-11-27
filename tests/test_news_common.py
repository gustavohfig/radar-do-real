"""Unit tests for ingestion.news_common (no network; in-memory DuckDB)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pytest

from ingestion import bronze_upsert, news_common
from ingestion.news_common import (
    _is_lock_error,
    canonical_json,
    dedupe_last,
    ensure_tables,
    html_to_text,
    load_batch,
    make_news_id,
    naive_utc,
    normalize_url,
)

RUN_TS = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


# ---- normalize_url -----------------------------------------------------------

@pytest.mark.parametrize("variant", [
    "http://www.example.com/a/b",
    "https://example.com/a/b/",
    "HTTPS://WWW.Example.COM/a/b#section",
    "https://example.com/a/b?utm_source=x&utm_medium=y",
    "https://example.com/a/b?oc=5",
    "https://example.com/a/b?fbclid=abc&gclid=def",
    "https://example.com:443/a/b",
    "http://example.com:80/a/b",
    "  https://example.com/a/b  ",
])
def test_normalize_url_variants_collapse(variant):
    assert normalize_url(variant) == "https://example.com/a/b"


def test_normalize_url_param_order_and_tracking_mix():
    a = normalize_url("https://x.com/p?b=2&a=1&utm_campaign=z")
    b = normalize_url("https://x.com/p?a=1&b=2")
    assert a == b == "https://x.com/p?a=1&b=2"


def test_normalize_url_keeps_meaningful_parts():
    assert normalize_url("https://x.com/Path/Case?id=7") == "https://x.com/Path/Case?id=7"  # path case kept
    assert normalize_url("https://x.com:8080/p") == "https://x.com:8080/p"                # non-default port kept
    assert normalize_url("https://x.com/p?id=") == "https://x.com/p?id="                  # blank value kept
    assert normalize_url("https://x.com") == "https://x.com/"
    assert normalize_url("https://x.com/") == "https://x.com/"


def test_normalize_url_google_redirector_drops_oc():
    u = "https://news.google.com/rss/articles/CBMiXkFVX3lxTE?oc=5"
    assert normalize_url(u) == "https://news.google.com/rss/articles/CBMiXkFVX3lxTE"


@pytest.mark.parametrize("bad", ["http://example.com:abc/x", "not a url", "https:///path", ""])
def test_normalize_url_bad_url_raises(bad):
    with pytest.raises(ValueError):  # build_row turns it into BadUrlError: only that item is skipped
        normalize_url(bad)


def test_make_news_id_stable_and_source_scoped():
    a = make_news_id("gdelt", "https://x.com/a")
    assert a == make_news_id("gdelt", "https://x.com/a")
    assert len(a) == 32 and int(a, 16) >= 0
    assert a != make_news_id("google_news", "https://x.com/a")


def test_canonical_json_is_order_independent():
    assert canonical_json({"b": 1, "a": "é"}) == canonical_json({"a": "é", "b": 1}) == '{"a":"é","b":1}'


def test_html_to_text():
    assert html_to_text(None) is None
    assert html_to_text("   ") is None
    assert html_to_text('<a href="x">Dólar&nbsp;sobe</a>&nbsp;&nbsp;<font>G1</font>') == "Dólar sobe G1"  # \s (unicode) also collapses NBSP
    assert html_to_text("<b>a</b>\n\n<i>b</i>") == "a b"


def test_naive_utc():
    brt = timezone(timedelta(hours=-3))
    assert naive_utc(datetime(2026, 11, 20, 21, 0, tzinfo=brt)) == datetime(2026, 11, 21, 0, 0)
    with pytest.raises(ValueError):
        naive_utc(datetime(2026, 11, 20, 21, 0))


# ---- lock detection / open_db -------------------------------------------------

@pytest.mark.parametrize("msg", [
    'IO Error: Could not set lock on file "/data/radar.duckdb": Conflicting lock is held in python (PID 123)',
    'IO Error: Cannot open file "C:\\data\\radar.duckdb": The process cannot access the file because it is '
    'being used by another process. File is already open in C:\\venv\\python.exe (PID 4567)',
])
def test_is_lock_error_linux_and_windows(msg):
    assert _is_lock_error(duckdb.IOException(msg))


def test_is_lock_error_other_io_error():
    assert not _is_lock_error(duckdb.IOException('IO Error: Cannot open file "x": No such file or directory'))


def test_is_lock_error_does_not_match_block():  # was xfail: fixed with exact messages
    assert not _is_lock_error(duckdb.IOException("IO Error: Corrupted database file: invalid block checksum"))


def test_open_db_retries_on_lock_then_connects(monkeypatch, tmp_path):
    calls, sleeps = [], []
    real = news_common.connect_db

    def flaky(path):
        calls.append(path)
        if len(calls) < 3:
            raise duckdb.IOException("Could not set lock on file")
        return real(path)

    monkeypatch.setattr(news_common, "connect_db", flaky)
    monkeypatch.setattr(news_common.time, "sleep", sleeps.append)
    with news_common.open_db(tmp_path / "t.duckdb") as con:
        assert con.execute("select 1").fetchall() == [(1,)]
    assert len(calls) == 3 and sleeps == [news_common.LOCK_WAIT_S] * 2


def test_open_db_non_lock_error_raises_at_once(monkeypatch, tmp_path):
    sleeps = []

    def broken(path):
        raise duckdb.IOException("No such file or directory")

    monkeypatch.setattr(news_common, "connect_db", broken)
    monkeypatch.setattr(news_common.time, "sleep", sleeps.append)
    with pytest.raises(duckdb.IOException):
        with news_common.open_db(tmp_path / "t.duckdb"):
            pass
    assert sleeps == []


def test_open_db_gives_up_after_retries(monkeypatch, tmp_path):
    monkeypatch.setattr(news_common, "LOCK_RETRIES", 3)
    monkeypatch.setattr(news_common.time, "sleep", lambda s: None)
    monkeypatch.setattr(news_common, "connect_db",
                        lambda p: (_ for _ in ()).throw(duckdb.IOException("already open in x")))
    with pytest.raises(duckdb.IOException):
        with news_common.open_db(tmp_path / "t.duckdb"):
            pass


def test_conn_factory_reuses_open_connection():
    con = duckdb.connect(":memory:")
    with news_common.conn_factory(con)() as c:
        assert c is con
    assert con.execute("select 2").fetchall() == [(2,)]  # nullcontext did not close it


# ---- dedupe / load_batch ------------------------------------------------------

def test_dedupe_last_keeps_last():
    import pandas as pd
    f = pd.DataFrame([{"k": 1, "v": "a"}, {"k": 1, "v": "b"}, {"k": 2, "v": "c"}])
    out, dropped = dedupe_last(f, ["k"])
    assert dropped == 1 and out.to_dict("records") == [{"k": 1, "v": "b"}, {"k": 2, "v": "c"}]


@pytest.fixture
def db(monkeypatch, tmp_path):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    con = duckdb.connect(":memory:")
    ensure_tables(con)
    yield con
    con.close()


def _news(url: str, query_id: str, title: str = "T", source: str = "gdelt") -> dict:
    norm = normalize_url(url)
    return {
        "news_id": make_news_id(source, norm), "source": source, "url": url, "url_normalized": norm,
        "title": title, "description": None, "publisher": None, "publisher_url": None,
        "domain": "x.com", "language": "English", "source_country": None,
        "published_at_utc": datetime(2026, 11, 20, 10, 0), "published_raw": "20261120T100000Z",
        "published_precision": "datetime", "loaded_by_query_id": query_id,
        "record_raw": canonical_json({"url": url, "title": title}),
    }


def _hits(rows: list[dict], query_id: str) -> list[dict]:
    return [{"news_id": r["news_id"], "query_id": query_id, "source": r["source"], "hit_raw": query_id}
            for r in rows]


def _log(query_id: str, fetched: datetime, n: int) -> list[dict]:
    return [{"source": "gdelt", "query_id": query_id, "window_start_utc": datetime(2026, 11, 20),
             "window_end_utc": datetime(2026, 11, 21), "fetched_at_utc": fetched, "query_text": "q",
             "http_status": 200, "item_count": n, "truncated": False}]


def _counts(con):
    return [con.execute(f"select count(*) from {t}").fetchall()[0][0]
            for t in (news_common.NEWS_TABLE, news_common.HIT_TABLE, news_common.LOG_TABLE)]


def test_load_batch_same_news_two_queries_one_row_two_hits(db, tmp_path):
    a = [_news("https://x.com/a", "q1"), _news("https://x.com/b", "q1")]
    b = [_news("http://www.x.com/a/?utm_source=z", "q2")]  # same article as a[0] after normalization
    n1, h1, _ = load_batch(db, a, _hits(a, "q1"), _log("q1", datetime(2026, 11, 27, 1), 2),
                           tmp_path / "f1.json", RUN_TS)
    # Second query sees the same story under a variant URL: record_raw differs (url) -> update, not insert.
    n2, h2, _ = load_batch(db, b, _hits(b, "q2"), _log("q2", datetime(2026, 11, 27, 2), 1),
                           tmp_path / "f2.json", RUN_TS + timedelta(minutes=1))
    assert (n1.inserted, h1.inserted) == (2, 2)
    assert n2.inserted == 0 and h2.inserted == 1
    assert _counts(db) == [2, 3, 2]
    assert db.execute("select query_id from bronze.news_query_hit where news_id = ? order by 1",
                      [a[0]["news_id"]]).fetchall() == [("q1",), ("q2",)]


def test_load_batch_identical_second_query_keeps_first_lineage(db, tmp_path):
    a = [_news("https://x.com/a", "q1")]
    b = [_news("https://x.com/a", "q2")]
    load_batch(db, a, _hits(a, "q1"), _log("q1", datetime(2026, 11, 27, 1), 1), tmp_path / "f1.json", RUN_TS)
    n2, h2, _ = load_batch(db, b, _hits(b, "q2"), _log("q2", datetime(2026, 11, 27, 2), 1),
                           tmp_path / "f2.json", RUN_TS + timedelta(hours=1))
    assert n2.unchanged == 1 and h2.inserted == 1
    [(qid, src, loaded)] = db.execute("select loaded_by_query_id, source_file, loaded_at from bronze.news").fetchall()
    assert (qid, src, loaded) == ("q1", "f1.json", RUN_TS.replace(tzinfo=None))


def test_load_batch_reload_is_unchanged(db, tmp_path):
    a = [_news("https://x.com/a", "q1"), _news("https://x.com/b", "q1")]
    log = _log("q1", datetime(2026, 11, 27, 1), 2)
    load_batch(db, a, _hits(a, "q1"), log, tmp_path / "f1.json", RUN_TS)
    n, h, _ = load_batch(db, a, _hits(a, "q1"), log, tmp_path / "f1.json", RUN_TS)
    assert (n.inserted, n.updated, n.unchanged) == (0, 0, 2)
    assert (h.inserted, h.updated, h.unchanged) == (0, 0, 2)
    assert _counts(db) == [2, 2, 1]  # same fetch log key: not duplicated


def test_load_batch_repeated_key_in_frame_does_not_raise(db, tmp_path):
    a = [_news("https://x.com/a", "q1", title="v1"), _news("https://www.x.com/a#frag", "q1", title="v2")]
    n, h, dropped = load_batch(db, a, _hits(a, "q1"), _log("q1", datetime(2026, 11, 27, 1), 2),
                               tmp_path / "f1.json", RUN_TS)
    assert dropped == 1 and n.inserted == 1 and h.inserted == 1
    assert db.execute("select title from bronze.news").fetchall() == [("v2",)]  # last wins


def test_load_batch_empty_still_logs(db, tmp_path):
    n, h, dropped = load_batch(db, [], [], _log("q1", datetime(2026, 11, 27, 1), 0), tmp_path / "f.json", RUN_TS)
    assert (n.inserted, h.inserted, dropped) == (0, 0, 0)
    assert _counts(db) == [0, 0, 1]


def test_load_batch_is_atomic(db, tmp_path, monkeypatch):
    a = [_news("https://x.com/a", "q1")]
    real = news_common.upsert_rows

    def fail_on_log(con, table, frame, key, change):
        if table == news_common.LOG_TABLE:
            raise duckdb.IOException("disk full")
        return real(con, table, frame, key, change)

    monkeypatch.setattr(news_common, "upsert_rows", fail_on_log)
    with pytest.raises(duckdb.IOException):
        load_batch(db, a, _hits(a, "q1"), _log("q1", datetime(2026, 11, 27, 1), 1), tmp_path / "f.json", RUN_TS)
    assert _counts(db) == [0, 0, 0]


def test_ensure_tables_idempotent():
    con = duckdb.connect(":memory:")
    ensure_tables(con)
    ensure_tables(con)
    cols = [r[0] for r in con.execute("describe bronze.news").fetchall()]
    assert cols == news_common.NEWS_COLUMNS
    assert [r[0] for r in con.execute("describe bronze.news_fetch_log").fetchall()] == news_common.LOG_COLUMNS
    assert [r[0] for r in con.execute("describe bronze.news_query_hit").fetchall()] == news_common.HIT_COLUMNS
    con.close()


def test_paths_are_relative_lineage(db, tmp_path):
    p = tmp_path / "data" / "bronze" / "news_gdelt" / "query=q1" / "f.json"
    a = [_news("https://x.com/a", "q1")]
    load_batch(db, a, _hits(a, "q1"), _log("q1", datetime(2026, 11, 27, 1), 1), p, RUN_TS)
    assert db.execute("select distinct source_file from bronze.news_fetch_log").fetchall() == [
        (Path("data/bronze/news_gdelt/query=q1/f.json").as_posix(),)]


# ---- Deadline / QueryFailures ---------------------------------------------------

def test_deadline_unlimited():
    d = news_common.Deadline(None)
    assert d.remaining() == float("inf") and not d.expired()


def test_deadline_counts_down(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(news_common.time, "monotonic", lambda: clock["t"])
    d = news_common.Deadline(2)  # 120 s
    assert d.remaining() == 120 and not d.expired()
    clock["t"] += 119
    assert d.remaining() == pytest.approx(1)
    clock["t"] += 5
    assert d.remaining() == 0 and d.expired()


def test_query_failures_real_excludes_throttled():
    exc = news_common.QueryFailures({"a": "Throttled: 429", "b": "GdeltQueryError: bad"}, {"a"})
    assert exc.real == {"b": "GdeltQueryError: bad"} and exc.throttled == {"a"}
    only_throttled = news_common.QueryFailures({"a": "x"}, {"a"})
    assert only_throttled.real == {}
