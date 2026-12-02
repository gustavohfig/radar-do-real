"""Unit tests for ingestion.news_google_rss (no network; fake HTTP, in-memory DuckDB)."""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta, timezone

import duckdb
import pytest

from ingestion import bronze_upsert, news_google_rss as g
from ingestion.common import HttpResponse
from ingestion.news_common import ensure_tables, make_news_id, normalize_url

Q1 = g.QUERIES["pt_cambio"]
Q2 = g.QUERIES["pt_bc_copom"]


def item(link: str, title: str = "Dólar sobe 1% - Valor Econômico", pub: str = "Fri, 20 Nov 2026 13:45:10 GMT",
         source: str = "Valor Econômico", source_url: str = "https://www.valor.com.br",
         desc: str | None = None) -> str:
    desc = desc if desc is not None else (
        f'&lt;a href="{link}" target="_blank"&gt;{title.rsplit(" - ", 1)[0]}&lt;/a&gt;'
        f'&amp;nbsp;&amp;nbsp;&lt;font color="#6f6f6f"&gt;{source}&lt;/font&gt;')
    return (f"<item><title>{title}</title><link>{link}</link>"
            f'<guid isPermaLink="false">{link.rsplit("/", 1)[-1].split("?")[0]}</guid>'
            f"<pubDate>{pub}</pubDate><description>{desc}</description>"
            f'<source url="{source_url}">{source}</source></item>')


def feed(*items: str) -> str:
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><rss version="2.0" '
            'xmlns:media="http://search.yahoo.com/mrss/"><channel><generator>NFE/5.0</generator>'
            "<title>q - Google News</title><link>https://news.google.com/search</link>"
            f"<language>pt-BR</language>{''.join(items)}</channel></rss>")


LINK_A = "https://news.google.com/rss/articles/CBMiAAA?oc=5"
LINK_B = "https://news.google.com/rss/articles/CBMiBBB?oc=5"


# ---- time zone / windows -----------------------------------------------------

def test_window_bounds_pst():
    assert g.window_bounds_utc(date(2026, 11, 20)) == (datetime(2026, 11, 20, 8), datetime(2026, 11, 21, 8))


def test_window_bounds_pdt():
    assert g.window_bounds_utc(date(2026, 7, 1)) == (datetime(2026, 7, 1, 7), datetime(2026, 7, 2, 7))


def test_window_bounds_dst_end_day_is_25h():
    s, e = g.window_bounds_utc(date(2026, 11, 1))  # PDT -> PST on 2026-11-01
    assert s == datetime(2026, 11, 1, 7) and e == datetime(2026, 11, 2, 8)


def test_search_text_pacific_day():
    assert g.search_text(Q1, date(2026, 11, 20)).endswith(" after:2026-11-20 before:2026-11-21")
    assert g.search_text(Q1, date(2026, 12, 31)).endswith("after:2026-12-31 before:2027-01-01")


@pytest.mark.parametrize("raw, expected, precision", [
    ("Fri, 20 Nov 2026 08:00:00 GMT", datetime(2026, 11, 20, 8), "date"),      # 00:00 PST
    ("Wed, 01 Jul 2026 07:00:00 GMT", datetime(2026, 7, 1, 7), "date"),        # 00:00 PDT
    ("Fri, 20 Nov 2026 07:00:00 GMT", datetime(2026, 11, 20, 7), "datetime"),  # 23:00 PST
    ("Wed, 01 Jul 2026 08:00:00 GMT", datetime(2026, 7, 1, 8), "datetime"),    # 01:00 PDT
    ("Fri, 20 Nov 2026 08:00:01 GMT", datetime(2026, 11, 20, 8, 0, 1), "datetime"),
    ("Fri, 20 Nov 2026 13:45:10 GMT", datetime(2026, 11, 20, 13, 45, 10), "datetime"),
    ("Fri, 20 Nov 2026 05:00:00 -0300", datetime(2026, 11, 20, 8), "date"),    # offset converted
    ("Fri, 20 Nov 2026 13:45:10 +0000", datetime(2026, 11, 20, 13, 45, 10), "datetime"),
])
def test_parse_pubdate(raw, expected, precision):
    ts, prec = g.parse_pubdate(raw)
    assert ts == expected and ts.tzinfo is None and prec == precision


@pytest.mark.parametrize("raw", ["Fri, 20 Nov 2026 13:45:10", "Fri, 20 Nov 2026 13:45:10 -0000"])
def test_parse_pubdate_without_zone_is_refused(raw):
    # No zone (or RFC 2822 '-0000' = unknown) gives a naive datetime: refused, never read as local time.
    with pytest.raises(ValueError):
        g.parse_pubdate(raw)


def test_parse_pubdate_garbage():
    with pytest.raises((ValueError, TypeError)):
        g.parse_pubdate("ontem")


# ---- titles / parsing ----------------------------------------------------------

@pytest.mark.parametrize("title, publisher, expected", [
    ("Dólar sobe - Valor Econômico", "Valor Econômico", "Dólar sobe"),
    ("  Dólar sobe - Valor Econômico  ", " Valor Econômico ", "Dólar sobe"),
    ("Dólar sobe - Valor", "Estadão", "Dólar sobe - Valor"),          # other suffix kept
    ("Dólar - alta - G1", "G1", "Dólar - alta"),                       # only the last suffix
    ("Dólar sobe", None, "Dólar sobe"),
    ("Dólar sobe - G1 - G1", "G1", "Dólar sobe - G1"),                 # stripped once
    ("Valor Econômico", "Valor Econômico", "Valor Econômico"),          # no ' - ' prefix: kept
])
def test_clean_title(title, publisher, expected):
    assert g.clean_title(title, publisher) == expected


def test_parse_items_valid_rss():
    recs = g.parse_items(feed(item(LINK_A), item(LINK_B, title="Copom mantém Selic - G1", source="G1",
                                                 source_url="https://g1.globo.com")))
    assert len(recs) == 2
    assert recs[0]["link"] == LINK_A and recs[0]["source"] == "Valor Econômico"
    assert recs[0]["source_url"] == "https://www.valor.com.br" and recs[0]["guid"] == "CBMiAAA"
    assert recs[1]["title"] == "Copom mantém Selic - G1"


def test_parse_items_empty_channel():
    assert g.parse_items(feed()) == []


def test_parse_items_not_rss():
    with pytest.raises(ValueError, match="unexpected"):
        g.parse_items("<html><body>consent.google.com</body></html>")
    with pytest.raises(ValueError, match="unexpected"):
        g.parse_items("<rss version='2.0'></rss>")  # no channel


@pytest.mark.parametrize("body", ["", "Too many requests", "<rss><channel><item></channel></rss>"])
def test_parse_items_invalid_xml(body):
    with pytest.raises(ValueError, match="not XML"):
        g.parse_items(body)


BILLION_LAUGHS = (
    '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
    + "".join(f'<!ENTITY lol{i} "{("&lol" + (str(i - 1) if i > 1 else "") + ";") * 10}">' for i in range(1, 10))
    + "]><rss><channel><item><title>&lol9;</title></item></channel></rss>"
)


def test_parse_items_billion_laughs_is_refused_fast():
    t0 = time.monotonic()
    with pytest.raises(ValueError, match="not XML"):  # expat >= 2.4 amplification limit
        g.parse_items(BILLION_LAUGHS)
    assert time.monotonic() - t0 < 10


def test_parse_items_external_entity_is_not_resolved(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET", encoding="utf-8")
    xxe = (f'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM "{secret.as_uri()}">]>'
           "<rss><channel><item><title>&x;</title><link>l</link></item></channel></rss>")
    try:
        recs = g.parse_items(xxe)
    except ValueError:
        return  # expat refuses the undefined external entity: fine
    assert all("TOP-SECRET" not in (r["title"] or "") for r in recs)


# ---- build_row -----------------------------------------------------------------

def rec_of(xml_item: str) -> dict:
    return g.parse_items(feed(xml_item))[0]


def test_build_row_basic():
    row = g.build_row(rec_of(item(LINK_A)), Q1)
    assert row["news_id"] == make_news_id("google_news", "https://news.google.com/rss/articles/CBMiAAA")
    assert row["url"] == LINK_A and row["url_normalized"].endswith("CBMiAAA")
    assert row["title"] == "Dólar sobe 1%"
    assert row["description"] is None                       # only repeats title + publisher
    assert row["domain"] == "valor.com.br" and row["publisher"] == "Valor Econômico"
    assert (row["language"], row["source_country"]) == ("pt-BR", "BR")
    assert row["published_at_utc"] == datetime(2026, 11, 20, 13, 45, 10)
    assert row["published_precision"] == "datetime" and row["loaded_by_query_id"] == "pt_cambio"
    assert "pubDate" not in json.loads(row["record_raw"])
    assert json.loads(row["record_raw"])["title"] == "Dólar sobe 1% - Valor Econômico"  # raw title kept


def test_build_row_record_raw_stable_when_only_pubdate_changes():
    a = g.build_row(rec_of(item(LINK_A, pub="Wed, 25 Nov 2026 02:52:33 GMT")), Q1)
    b = g.build_row(rec_of(item(LINK_A, pub="Wed, 25 Nov 2026 11:52:33 GMT")), Q2)  # +9 h, other query
    assert a["news_id"] == b["news_id"] and a["record_raw"] == b["record_raw"]
    assert a["published_at_utc"] != b["published_at_utc"]


def test_build_row_record_raw_changes_with_title():
    a = g.build_row(rec_of(item(LINK_A, title="X - Itatiaia", source="Itatiaia")), Q1)
    b = g.build_row(rec_of(item(LINK_A, title="X - Rádio Itatiaia", source="Rádio Itatiaia")), Q1)
    assert a["news_id"] == b["news_id"] and a["record_raw"] != b["record_raw"]


def test_build_row_informative_description_kept():
    row = g.build_row(rec_of(item(LINK_A, desc="&lt;p&gt;BC vende US$ 1 bi em leilão&lt;/p&gt;")), Q1)
    assert row["description"] == "BC vende US$ 1 bi em leilão"


def test_build_row_edition_en():
    row = g.build_row(rec_of(item(LINK_A, title="Fed holds - Reuters", source="Reuters",
                                  source_url="https://www.reuters.com")), g.QUERIES["en_fed_v2"])
    assert (row["language"], row["source_country"], row["title"]) == ("en-US", "US", "Fed holds")


def test_build_row_midnight_pacific_is_date_precision():
    row = g.build_row(rec_of(item(LINK_A, pub="Fri, 20 Nov 2026 08:00:00 GMT")), Q1)
    assert row["published_precision"] == "date"


def test_build_row_without_source_element():
    rec = rec_of(item(LINK_A))
    rec.update(source=None, source_url=None)
    row = g.build_row(rec, Q1)
    assert row["domain"] is None and row["title"] == "Dólar sobe 1% - Valor Econômico"


@pytest.mark.parametrize("missing", ["link", "title", "pubDate"])
def test_build_rows_bad_item_is_skipped_with_context(missing, caplog):
    bad = rec_of(item(LINK_A))
    bad[missing] = None
    good = rec_of(item(LINK_B))
    with caplog.at_level("WARNING"):
        rows = g.build_rows([bad, good], Q1, date(2026, 11, 20))
    assert [r["url"] for r in rows] == [LINK_B]
    assert "pt_cambio 2026-11-20 item #0 skipped (malformed" in caplog.text


# ---- ingest_window / run (fake HTTP, in-memory DB) --------------------------------

@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(g, "BRONZE_DIR", tmp_path / "data" / "bronze")
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    con = duckdb.connect(":memory:")
    ensure_tables(con)
    bodies: dict[tuple[str, str], str] = {}
    calls: list[dict] = []

    def fake_get(session, url, params, **kw):
        calls.append(params)
        key = (params["hl"], params["q"])
        return HttpResponse(200, f"{url}?q=...", "application/xml; charset=utf-8",
                            bodies.get(key, feed()))

    monkeypatch.setattr(g, "get_with_retry", fake_get)
    yield con, bodies, calls
    con.close()


def counts(con):
    return [con.execute(f"select count(*) from bronze.{t}").fetchall()[0][0]
            for t in ("news", "news_query_hit", "news_fetch_log")]


def test_same_article_two_queries_one_news_two_hits(env):
    con, bodies, _ = env
    day = date(2026, 11, 20)
    bodies[("pt-BR", g.search_text(Q1, day))] = feed(item(LINK_A), item(LINK_B))
    bodies[("pt-BR", g.search_text(Q2, day))] = feed(item(LINK_A.replace("?oc=5", "")))
    s1 = g.ingest_window(lambda: _null(con), None, Q1, day)
    s2 = g.ingest_window(lambda: _null(con), None, Q2, day)
    assert (s1.news.inserted, s1.hits.inserted) == (2, 2)
    assert (s2.news.inserted, s2.hits.inserted) == (0, 1)
    assert counts(con) == [2, 3, 2]


def test_reload_same_window_is_unchanged(env):
    con, bodies, _ = env
    day = date(2026, 11, 20)
    bodies[("pt-BR", g.search_text(Q1, day))] = feed(item(LINK_A), item(LINK_B))
    g.ingest_window(lambda: _null(con), None, Q1, day)
    s = g.ingest_window(lambda: _null(con), None, Q1, day)
    assert (s.news.inserted, s.news.updated, s.news.unchanged) == (0, 0, 2)
    assert (s.hits.inserted, s.hits.unchanged) == (0, 2)
    assert counts(con) == [2, 2, 2]  # one fetch-log row per request


def test_pubdate_shift_on_reload_does_not_update(env):
    con, bodies, _ = env
    day = date(2026, 11, 25)
    key = ("pt-BR", g.search_text(Q1, day))
    bodies[key] = feed(item(LINK_A, pub="Wed, 25 Nov 2026 02:52:33 GMT"))
    g.ingest_window(lambda: _null(con), None, Q1, day)
    bodies[key] = feed(item(LINK_A, pub="Wed, 25 Nov 2026 11:52:33 GMT"))
    s = g.ingest_window(lambda: _null(con), None, Q1, day)
    assert s.news.unchanged == 1
    assert con.execute("select published_at_utc from bronze.news").fetchall() == [(datetime(2026, 11, 25, 2, 52, 33),)]


def test_repeated_item_in_one_feed_does_not_raise(env):
    con, bodies, _ = env
    day = date(2026, 11, 20)
    bodies[("pt-BR", g.search_text(Q1, day))] = feed(item(LINK_A), item(LINK_A), item(LINK_A.replace("?oc=5", "")))
    s = g.ingest_window(lambda: _null(con), None, Q1, day)
    assert s.items == 3 and s.news.inserted == 1 and s.hits.inserted == 1
    assert con.execute("select item_count from bronze.news_fetch_log").fetchall() == [(3,)]


def test_fetch_log_window_and_truncation(env, tmp_path):
    con, bodies, _ = env
    day = date(2026, 11, 20)
    bodies[("pt-BR", g.search_text(Q1, day))] = feed(*[item(f"https://news.google.com/rss/articles/X{i}?oc=5")
                                                       for i in range(100)])
    s = g.ingest_window(lambda: _null(con), None, Q1, day)
    assert s.truncated and s.items == 100
    [(ws, we, trunc, status, src)] = con.execute(
        "select window_start_utc, window_end_utc, truncated, http_status, source_file from bronze.news_fetch_log").fetchall()
    assert (ws, we, trunc, status) == (datetime(2026, 11, 20, 8), datetime(2026, 11, 21, 8), True, 200)
    meta = json.loads((tmp_path / src).read_text(encoding="utf-8"))
    assert meta["metadata"]["truncated"] is True and meta["metadata"]["window_day_pacific"] == "2026-11-20"
    assert meta["response"]["body"].startswith("<?xml")


def test_not_rss_body_fails_before_any_write(env, tmp_path):
    con, bodies, _ = env
    day = date(2026, 11, 20)
    bodies[("pt-BR", g.search_text(Q1, day))] = "<html>captcha</html>"
    with pytest.raises(ValueError):
        g.ingest_window(lambda: _null(con), None, Q1, day)
    assert counts(con) == [0, 0, 0]


def test_resolve_start(env):
    con, bodies, _ = env
    today = date(2026, 11, 27)
    conn = lambda: _null(con)  # noqa: E731
    assert g.resolve_start(conn, Q1, None, today, 1) == today - timedelta(days=g.DEFAULT_INITIAL_DAYS - 1)
    assert g.resolve_start(conn, Q1, date(2026, 10, 1), today, 1) == date(2026, 10, 1)
    g.ingest_window(conn, None, Q1, date(2026, 11, 20))
    assert g.resolve_start(conn, Q1, None, today, 1) == date(2026, 11, 19)
    assert g.resolve_start(conn, Q2, None, today, 1) == today - timedelta(days=6)  # per query


def test_resolve_start_pdt_window(env):
    con, _, _ = env
    conn = lambda: _null(con)  # noqa: E731
    g.ingest_window(conn, None, Q1, date(2026, 7, 1))  # window start 07:00 UTC
    assert g.resolve_start(conn, Q1, None, date(2026, 7, 5), 0) == date(2026, 7, 1)


def test_run_requests_one_window_per_day_per_query(env):
    con, _, calls = env
    out = g.run(con, ["pt_cambio", "en_dollar"], start=date(2026, 11, 20), end=date(2026, 11, 22))
    assert [(s.query_id, s.day) for s in out] == [
        ("pt_cambio", date(2026, 11, 20)), ("pt_cambio", date(2026, 11, 21)), ("pt_cambio", date(2026, 11, 22)),
        ("en_dollar", date(2026, 11, 20)), ("en_dollar", date(2026, 11, 21)), ("en_dollar", date(2026, 11, 22))]
    assert [c["hl"] for c in calls] == ["pt-BR"] * 3 + ["en-US"] * 3
    assert counts(con)[2] == 6


def test_run_end_capped_at_today(env):
    con, _, calls = env
    today = datetime.now(g.PACIFIC).date()
    g.run(con, ["pt_cambio"], start=today - timedelta(days=1), end=today + timedelta(days=5))
    assert len(calls) == 2


def test_catalog_queries_and_retired_are_disjoint():
    assert not set(g.QUERIES) & set(g.RETIRED_QUERIES)
    assert all(q.edition in g.EDITIONS for q in g.QUERIES.values())
    assert all(q.query_id == k for k, q in g.QUERIES.items())


def _null(con):
    from contextlib import nullcontext
    return nullcontext(con)


def test_news_id_from_link_without_oc_matches():
    assert normalize_url(LINK_A) == normalize_url(LINK_A.replace("?oc=5", ""))


# ---- malformed items: skipped unless most of the window is bad (dec/2026) ------------------------

def test_window_with_one_malformed_item_is_kept_and_counted(env):
    con, bodies, _ = env
    day = date(2026, 11, 20)
    bad = item("https://news.google.com/rss/articles/CBMiCCC?oc=5", pub="not a date")
    bodies[("pt-BR", g.search_text(Q1, day))] = feed(item(LINK_A), bad, item(LINK_B))
    s = g.ingest_window(lambda: _null(con), None, Q1, day)
    assert (s.items, s.skipped, s.news.inserted, s.truncated) == (3, 1, 2, False)
    assert counts(con) == [2, 2, 1]
    assert con.execute("select item_count from bronze.news_fetch_log").fetchone() == (3,)


def test_window_with_most_items_malformed_fails_and_is_not_logged(env):
    con, bodies, _ = env
    day = date(2026, 11, 20)
    bads = [item(f"https://news.google.com/rss/articles/CBMi{i}?oc=5", pub="garbage") for i in range(4)]
    bodies[("pt-BR", g.search_text(Q1, day))] = feed(item(LINK_A), *bads)  # 4 of 5 malformed
    with pytest.raises(ValueError, match="4 of 5 items malformed"):
        g.ingest_window(lambda: _null(con), None, Q1, day)
    assert counts(con) == [0, 0, 0]


def test_google_cli_prints_skipped(monkeypatch, tmp_path, capsys):
    from ingestion.bronze_upsert import UpsertCounts
    stats = [g.WindowStats("pt_cambio", date(2026, 11, 20), 3, False, UpsertCounts(inserted=2),
                           UpsertCounts(inserted=2), skipped=1)]
    monkeypatch.setattr(g, "run", lambda *a, **k: stats)
    code = g.main(["--db", str(tmp_path / "t.duckdb"), "--queries", "pt_cambio"])
    out = capsys.readouterr().out
    assert code == 0 and "query=pt_cambio windows=1 truncated=0 items=3 skipped=1 news_inserted=2" in out
