"""dbt project checks without network: `dbt parse`, and `dbt build` on a tiny synthetic bronze DuckDB.

The build test creates the five bronze tables with ~3 years of plausible data (2021-02 to 2023), so every model, the seed
and all data tests (including the leakage tests) run end to end in a temp dir, never touching data/ or dbt/target.
"""

from __future__ import annotations

import math
import os
import random
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pytest

from ingestion import fred_first_release as ffr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DBT_DIR = PROJECT_ROOT / "dbt"
HOLIDAYS_CSV = DBT_DIR / "seeds" / "br_holidays.csv"
# Yahoo ticker not used by gold: extra bars for the partial-bar filter tests do not touch any feature.
PARTIAL_TICKER, PARTIAL_TZ = "USDBRL=X", "Europe/London"

pytest.importorskip("dbt.cli.main")


def _run_dbt(args: list[str], tmp_path: Path, db_path: Path) -> subprocess.CompletedProcess[str]:
    """Run the dbt CLI with target/log paths inside tmp_path and the dev target pointed at db_path."""
    env = dict(os.environ, RADAR_DUCKDB_DEV_PATH=str(db_path), DBT_SEND_ANONYMOUS_USAGE_STATS="false")
    cmd = [
        sys.executable, "-m", "dbt.cli.main", *args,
        "--profiles-dir", str(DBT_DIR), "--project-dir", str(DBT_DIR), "--target", "dev",
        "--target-path", str(tmp_path / "target"), "--log-path", str(tmp_path / "logs"),
    ]
    return subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=300)


def _br_holidays() -> set[date]:
    """Holiday dates from the dbt seed (first column)."""
    lines = HOLIDAYS_CSV.read_text(encoding="utf-8").splitlines()[1:]
    return {date.fromisoformat(line.split(",")[0]) for line in lines if line.strip()}


def _weekdays(start: date, end: date) -> list[date]:
    """All Monday-Friday dates in [start, end]."""
    days, d = [], start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


# ALFRED-like first releases for the fixture, plus the anomalies silver.fred must route to the calendar rule.
FIRST_RELEASE_ANOMALIES = {
    ("VIXCLS", date(2023, 6, 19)): date(2023, 6, 16),    # first vintage BEFORE the observation (US holiday)
    ("DGS10", date(2021, 1, 4)): date(2021, 3, 1),       # bulk load (> 30 days): not a publication date
}
FIRST_RELEASE_MISSING = {("DFF", date(2023, 12, 23)), ("DCOILBRENTEU", date(2023, 12, 27))}  # not in ALFRED yet


def _next_weekday(d: date) -> date:
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def _first_release(series_id: str, d: date) -> date:
    """Plausible first-release lag per series (VIX same day, Treasuries/DFF next weekday, Brent the Wednesday
    after obs + 2 days, H.10 the Monday after the week)."""
    if series_id == "VIXCLS":
        return d
    if series_id in ("DGS10", "DGS2", "DFF"):
        return _next_weekday(d)
    if series_id == "DCOILBRENTEU":
        x = d + timedelta(days=2)
        return x + timedelta(days=(2 - x.weekday()) % 7)
    return d + timedelta(days=7 - d.weekday())  # DTWEXBGS


def _first_releases(fred: list[tuple]) -> list[tuple]:
    """(series_id, obs_date, first_release_date, value, value_raw) for the six first-release series."""
    out = []
    for sid, d, value, raw, _, _ in fred:
        if sid not in ffr.SERIES or (sid, d) in FIRST_RELEASE_MISSING:
            continue
        out.append((sid, d, FIRST_RELEASE_ANOMALIES.get((sid, d), _first_release(sid, d)), value, raw))
    return out


def _build_fixture_db(path: Path) -> None:
    """Create bronze.* with 2023 synthetic data that satisfies the source contracts and the dbt tests."""
    rng = random.Random(42)
    holidays = _br_holidays()
    loaded = datetime(2024, 1, 10, 12, 0)
    # PTAX must cover the release of the first IPCA month (Jan/2021 -> Feb/2021): silver keeps every month.
    br_days = [d for d in _weekdays(date(2021, 2, 1), date(2023, 12, 29)) if d not in holidays]
    us_days = _weekdays(date(2021, 1, 4), date(2023, 12, 29))

    sgs, px = [], 5.2
    for d in br_days:
        px *= math.exp(rng.gauss(0, 0.008))
        sgs += [(1, d, round(px, 4), loaded), (10813, d, round(px - 0.0006, 4), loaded)]
        sgs += [(11, d, 0.050788, loaded), (1178, d, 13.65, loaded), (12, d, 0.050788, loaded)]
    d = date(2021, 1, 1)
    while d <= date(2023, 12, 31):
        sgs.append((432, d, 13.75, loaded))
        d += timedelta(days=1)
    # IPCA: silver keeps every month >= 1994-06 and needs 11 earlier rows for the 12m figure, and each month
    # must be released inside the PTAX range. 11 pre-Real months (filtered out by silver) feed the window.
    ipca_months = [date(1993 + (6 + k) // 12, (6 + k) % 12 + 1, 1) for k in range(11)]  # 1993-07..1994-05
    ipca_months += [date(y, m, 1) for y in (2021, 2022, 2023) for m in range(1, 13)]
    sgs += [(433, m, 0.4, loaded) for m in ipca_months]

    fred = []
    levels = {"DTWEXBGS": 120.0, "DGS10": 3.8, "DGS2": 4.2, "VIXCLS": 18.0, "DCOILBRENTEU": 82.0, "DEXBZUS": 5.2}
    for d in us_days:
        for sid in levels:
            levels[sid] *= math.exp(rng.gauss(0, 0.01))
            fred.append((sid, d, levels[sid], f"{levels[sid]:.4f}", date(2024, 1, 9), loaded))
    d = date(2021, 1, 1)
    while d <= date(2023, 12, 29):
        fred.append(("DFF", d, 4.33, "4.33", date(2024, 1, 9), loaded))
        d += timedelta(days=1)

    yahoo = []
    tickers = {"^BVSP": (110000.0, "America/Sao_Paulo"), "EWZ": (30.0, "America/New_York"),
               "DX-Y.NYB": (103.0, "America/New_York"), "USDBRL=X": (5.2, "Europe/London"),
               # Phase 5.3: VIX, Brent and the 10y yield come from Yahoo closes (D-1), not from FRED
               "^VIX": (18.0, "America/Chicago"), "BZ=F": (82.0, "America/New_York"),
               "^TNX": (3.8, "America/New_York")}
    for tk, (lvl, tz) in tickers.items():
        for d in us_days:
            lvl *= math.exp(rng.gauss(0, 0.01))
            yahoo.append((tk, d, lvl, lvl * 1.01, lvl * 0.99, lvl, lvl, 0, "USD", tz, "{}", "fixture", loaded))
    # Partial-bar filter (silver.yahoo_daily drops date >= today in the exchange time zone, by the build clock):
    # one bar for "today" (must be dropped) and one for 3 days ago (must be kept).
    today_local = datetime.now(ZoneInfo(PARTIAL_TZ)).date()
    for d in (today_local, today_local - timedelta(days=3)):
        yahoo.append((PARTIAL_TICKER, d, 5.0, 5.05, 4.95, 5.0, 5.0, 0, "BRL", PARTIAL_TZ, "{}", "fixture", loaded))

    focus = []
    for d in _weekdays(date(2021, 1, 4), date(2023, 12, 29)):
        for ind, val in (("Câmbio", 5.25), ("Selic", 12.5), ("IPCA", 5.0)):
            for ref in (d.year, d.year + 1):
                focus.append(("ExpectativasMercadoAnuais", ind, "", d, str(ref), 0, val, val, 0.1, val - 1,
                              val + 1, 100, loaded))
        for k in range(0, 3):
            ref_m = date(d.year + (d.month - 1 + k) // 12, (d.month - 1 + k) % 12 + 1, 1)
            focus.append(("ExpectativaMercadoMensais", "Câmbio", "", d, ref_m.strftime("%m/%Y"), 0, 5.2, 5.2,
                          0.1, 5.0, 5.4, 80, loaded))

    con = duckdb.connect(str(path))
    try:
        con.execute("create schema bronze")
        con.execute("create table bronze.bcb_sgs(series_code integer, date date, value double, loaded_at timestamp)")
        con.executemany("insert into bronze.bcb_sgs values (?, ?, ?, ?)", sgs)
        con.execute("create table bronze.fred(series_id varchar, date date, value double, value_raw varchar, "
                    "realtime_start date, loaded_at timestamp)")
        con.executemany("insert into bronze.fred values (?, ?, ?, ?, ?, ?)", fred)
        con.execute(ffr.DDL)
        con.executemany(f"insert into {ffr.TABLE} values (?, ?, ?, ?, ?, ?, ?)",
                        [(sid, d, rel, v, raw, "fixture", loaded) for sid, d, rel, v, raw in _first_releases(fred)])
        con.execute("create table bronze.yahoo(ticker varchar, date date, open double, high double, low double, "
                    "close double, adj_close double, volume bigint, currency varchar, exchange_tz varchar, "
                    "record_raw varchar, source_file varchar, loaded_at timestamp)")
        con.executemany("insert into bronze.yahoo values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", yahoo)
        con.execute("create table bronze.yahoo_intraday(ticker varchar, interval varchar, ts_utc timestamp, "
                    "date_local date, open double, high double, low double, close double, volume bigint, "
                    "exchange_tz varchar, loaded_at timestamp)")
        con.execute("insert into bronze.yahoo_intraday values ('USDBRL=X', '1h', '2023-12-28 14:00', "
                    "'2023-12-28', 5.0, 5.01, 4.99, 5.0, 0, 'Europe/London', '2024-01-10 12:00')")
        # 1h bars relative to the build clock: one still open (started 30 min ago, dropped) and one closed.
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
        for ts in (now_utc - timedelta(minutes=30), now_utc - timedelta(hours=3)):
            con.execute("insert into bronze.yahoo_intraday values ('USDBRL=X', '1h', ?, ?, 5.0, 5.01, 4.99, 5.0, "
                        "0, 'Europe/London', ?)", [ts, ts.date(), now_utc])
        con.execute("create table bronze.bcb_focus(endpoint varchar, indicator varchar, indicator_detail varchar, "
                    "date date, reference varchar, calc_base integer, median double, mean double, std_dev double, "
                    "min double, max double, respondents integer, loaded_at timestamp)")
        con.executemany("insert into bronze.bcb_focus values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", focus)
    finally:
        con.close()


def test_dbt_parse(tmp_path: Path) -> None:
    """The project compiles (Jinja, refs, YAML, contracts) without touching any database."""
    result = _run_dbt(["parse"], tmp_path, tmp_path / "unused.duckdb")
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]


@pytest.fixture(scope="module")
def built_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Build the synthetic bronze once per module; returns (db_path, dbt target dir)."""
    tmp_path = tmp_path_factory.mktemp("dbt_build")
    db_path = tmp_path / "fixture.duckdb"
    _build_fixture_db(db_path)
    result = _run_dbt(["build"], tmp_path, db_path)
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-2000:]
    return db_path, tmp_path / "target"


def test_dbt_build_on_fixture(built_fixture: tuple[Path, Path]) -> None:
    """Seed + all models + all data tests (leakage tests included) pass on a synthetic 2023 bronze."""
    db_path, _ = built_fixture

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        n_rows, n_complete, n_target_null = con.execute(
            "select count(*), count(*) filter (where is_complete), count(*) filter (where target_ret_1d is null) "
            "from gold.features_daily where date >= '2023-01-01'"
        ).fetchone()
        n_ptax = con.execute(
            "select count(*) from bronze.bcb_sgs where series_code = 1 and date >= '2023-01-01'"
        ).fetchone()[0]
    finally:
        con.close()
    assert n_rows == n_ptax  # one gold row per published PTAX
    assert n_complete > 100  # features fill in after the 63-day warm-up
    assert n_target_null == 1  # only the last day has no D+1 PTAX yet


def test_yahoo_partial_bars_dropped_by_build_clock(built_fixture: tuple[Path, Path]) -> None:
    """The bar of the current exchange day and the 1h bar still open are dropped; closed bars are kept."""
    db_path, _ = built_fixture
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        # "today" as the FIXTURE computed it (its newest bar); recomputing it here races with London midnight
        fixture_today = con.execute(
            "select max(date) from bronze.yahoo where ticker = ? and date > '2024-01-01'", [PARTIAL_TICKER]
        ).fetchone()[0]
        daily = {r[0] for r in con.execute(
            "select date from silver.yahoo_daily where ticker = ? and date > '2024-01-01'", [PARTIAL_TICKER]
        ).fetchall()}
        n_intraday = con.execute(
            "select count(*) from silver.yahoo_intraday where ts_utc > '2024-01-01'"
        ).fetchone()[0]
    finally:
        con.close()
    if datetime.now(ZoneInfo(PARTIAL_TZ)).date() != fixture_today:
        pytest.skip("London midnight passed between the fixture and the build: 'today' changed")
    assert fixture_today - timedelta(days=3) in daily
    assert fixture_today not in daily
    assert n_intraday == 1  # the 3h-old bar stays, the 30-min-old (still open) bar is dropped


def _compiled_sql(target_dir: Path, model: str) -> str:
    """Compiled SELECT of a model from the build's target dir."""
    matches = list((target_dir / "compiled").rglob(f"{model}.sql"))
    assert len(matches) == 1, matches
    return matches[0].read_text(encoding="utf-8")


def test_yahoo_partial_filter_is_deterministic_with_a_fixed_clock(built_fixture: tuple[Path, Path]) -> None:
    """With now() pinned, silver.yahoo_daily is a pure function of bronze: the same clock gives the same rows,
    and exactly the bars dated >= the pinned exchange day are dropped (the only clock dependency)."""
    db_path, target_dir = built_fixture
    sql = _compiled_sql(target_dir, "yahoo_daily")
    assert sql.count("now()") == 1, "the model should read the clock in one place only"
    pinned = sql.replace("now()", "timestamptz '2023-06-15 15:00:00+00'")
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        run1 = con.execute(f"select * from ({pinned}) order by ticker, date").fetchall()
        run2 = con.execute(f"select * from ({pinned}) order by ticker, date").fetchall()
        n_bronze_before = con.execute(
            "select count(*) from bronze.yahoo where date < '2023-06-15'"
        ).fetchone()[0]
    finally:
        con.close()
    assert run1 == run2
    assert max(r[1] for r in run1) == date(2023, 6, 14)
    assert len(run1) == n_bronze_before  # synthetic bars are all clean: only the clock filter removes rows


def _rule_release(series_id: str, d: date) -> date:
    """Calendar rule of silver.fred for the fixture (no US holidays: DGS10 has every weekday)."""
    if series_id in ("DGS10", "DGS2", "DFF", "VIXCLS"):
        return _next_weekday(_next_weekday(d))  # 2nd US business day after the observation
    if series_id == "DCOILBRENTEU":
        x = d + timedelta(days=2)
        return x + timedelta(days=(2 - x.weekday()) % 7)  # first Wednesday >= obs + 2
    return d + timedelta(days=7 - d.weekday())  # H.10: Monday after the observation week


def test_first_release_path_on_fixture(built_fixture: tuple[Path, Path]) -> None:
    """silver.fred.release_date == greatest(calendar rule, strict ALFRED vintage), the vintage counting only if
    obs < vintage <= obs + 30 (same-day, earlier and bulk vintages and observations missing from ALFRED fall
    back to the rule); available_date is the first BR business day after it; and the gold never uses a
    DFF/DGS2/DTWEXBGS value on or before its release (recomputed here in Python)."""
    db_path, _ = built_fixture
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        silver = con.execute(
            "select series_id, obs_date, release_date, rule_release_date, release_source, available_date "
            "from silver.fred where series_id in ('DCOILBRENTEU', 'DGS10', 'DGS2', 'DFF', 'VIXCLS', 'DTWEXBGS')"
        ).fetchall()
        fr = {(s, d): r for s, d, r in con.execute(
            f"select series_id, obs_date, first_release_date from {ffr.TABLE}").fetchall()}
        br_days = [r[0] for r in con.execute(
            "select date from silver.calendar_br where is_business_day order by 1").fetchall()]
        used = con.execute("""
            select date, 'DFF', date - dff_age_days from gold.features_daily where dff_age_days is not null
            union all select date, 'DGS2', date - dgs2_age_days from gold.features_daily where dgs2_age_days is not null
            union all select date, 'DTWEXBGS', dtwexbgs_obs_date from gold.features_daily
                      where dtwexbgs_obs_date is not null""").fetchall()
    finally:
        con.close()
    assert silver and used
    by_key = {(s, d): (rel, rule, source, avail) for s, d, rel, rule, source, avail in silver}
    n_alfred = 0
    for (sid, d), (rel, rule, source, avail) in by_key.items():
        exp_rule = _rule_release(sid, d)
        v = fr.get((sid, d))
        strict = v if v is not None and d < v <= d + timedelta(days=30) else None
        expected = max(exp_rule, strict) if strict else exp_rule
        assert (rule, rel) == (exp_rule, expected), (sid, d)
        assert source == ("alfred" if strict and strict > exp_rule else "rule"), (sid, d)
        n_alfred += source == "alfred"
        assert avail == next((b for b in br_days if b > rel), None), (sid, d)
    # fixture lags: VIX same day (ignored) and DGS/DFF next weekday (< rule) never win; Brent/H.10 tie the rule
    assert n_alfred == 0
    for key in FIRST_RELEASE_ANOMALIES:
        assert by_key[key][0] == _rule_release(*key)
    leaks = [(d, s, o) for d, s, o in used if by_key[(s, o)][0] >= d]
    assert leaks == []


def test_first_release_vintage_later_than_rule_wins(tmp_path: Path) -> None:
    """A strict vintage AFTER the rule delays the value (release_source = 'alfred'), compiled against a tiny
    bronze so the greatest() branch is exercised, not only the rule."""
    db_path = tmp_path / "late.duckdb"
    _build_fixture_db(db_path)
    con = duckdb.connect(str(db_path))
    try:
        # DFF obs Wed 2023-03-01: rule = Fri 2023-03-03; vintage Tue 2023-03-07 (later) must win
        con.execute(f"update {ffr.TABLE} set first_release_date = date '2023-03-07' "
                    "where series_id = 'DFF' and obs_date = date '2023-03-01'")
    finally:
        con.close()
    result = _run_dbt(["build", "--select", "+fred", "--exclude", "test_type:data"], tmp_path, db_path)
    assert result.returncode == 0, result.stdout[-4000:]
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute("select release_date, rule_release_date, release_source, available_date from silver.fred "
                          "where series_id = 'DFF' and obs_date = date '2023-03-01'").fetchone()
    finally:
        con.close()
    assert row == (date(2023, 3, 7), date(2023, 3, 3), "alfred", date(2023, 3, 8))
