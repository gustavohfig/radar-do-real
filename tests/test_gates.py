"""scripts/daily_gate.py and scripts/backfill_gate.py: backup crons and the backfill yield rule (no network)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import urllib.error
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import backfill_gate as bg  # noqa: E402
import daily_gate as dg  # noqa: E402

from tests.test_workflows import BACKFILL, DAILY, _bash, _step  # noqa: E402

PRIMARY = "17 22 * * 1-5"
BACKUP = "17 1,4,7,10,13 * * 2-6"
D = date.fromisoformat


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(dg.time, "sleep", lambda s: None)


# ---------------------------------------------------------------- daily_gate.decide

@pytest.mark.parametrize("event, sched, ptax, pub, run", [
    ("workflow_dispatch", None, D("2026-12-01"), D("2026-12-01"), True),   # manual: always
    ("schedule", PRIMARY, D("2026-12-01"), D("2026-12-01"), True),         # primary: always (fred_first_seen)
    ("schedule", PRIMARY + " ", None, None, True),                         # whitespace tolerated
    ("schedule", BACKUP, D("2026-12-01"), D("2026-12-01"), False),         # already published
    ("schedule", BACKUP, D("2026-12-01"), D("2026-12-02"), False),         # published ahead of the SGS answer
    ("schedule", BACKUP, D("2026-12-01"), D("2026-11-30"), True),          # forecast missing
    ("schedule", BACKUP, None, D("2026-12-01"), True),                     # BCB lookup failed: fail open
    ("schedule", BACKUP, D("2026-12-01"), None, True),                     # GitHub lookup failed: fail open
])
def test_decide(event, sched, ptax, pub, run) -> None:
    ok, reason = dg.decide(event, sched, PRIMARY, ptax, pub)
    assert ok is run and reason


def test_decide_holiday_and_weekend() -> None:
    # Tue 2026-11-03 hypothetical holiday: newest PTAX is Mon 02/11; the Tue primary republished as_of Mon -> skip
    assert dg.decide("schedule", BACKUP, PRIMARY, D("2026-11-02"), D("2026-11-02"))[0] is False
    # Saturday-morning backup (UTC day 6): newest PTAX Friday, Friday forecast published -> skip
    assert dg.decide("schedule", BACKUP, PRIMARY, D("2026-11-27"), D("2026-11-27"))[0] is False


# ---------------------------------------------------------------- lookups (fake HTTP)

class _Resp:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self) -> bytes:
        return self.body


def _fake_urlopen(monkeypatch, body: bytes | Exception, seen: list | None = None):
    def urlopen(req, timeout):
        assert timeout == dg.TIMEOUT_S
        if seen is not None:
            seen.append(req)
        if isinstance(body, Exception):
            raise body
        return _Resp(body)
    monkeypatch.setattr(dg.urllib.request, "urlopen", urlopen)


SGS = json.dumps([{"data": "27/11/2026", "valor": "5.5"}, {"data": "01/12/2026", "valor": "5.4"},
                  {"data": "30/11/2026", "valor": "5.3"}]).encode()


def test_ptax_last_date_parses_sgs(monkeypatch) -> None:
    _fake_urlopen(monkeypatch, SGS)
    assert dg.ptax_last_date() == D("2026-12-01")


@pytest.mark.parametrize("body", [b"", b"not json", b"[]", b'{"erro": "x"}', b'[{"x": 1}]',
                                  urllib.error.URLError("down")])
def test_ptax_last_date_failure_is_none(monkeypatch, body) -> None:
    _fake_urlopen(monkeypatch, body)
    assert dg.ptax_last_date() is None


def test_previous_ptax_date_excludes_today(monkeypatch) -> None:
    _fake_urlopen(monkeypatch, SGS)
    assert bg.previous_ptax_date(D("2026-12-01")) == D("2026-11-30")   # today's PTAX already out: ignored
    assert bg.previous_ptax_date(D("2026-12-02")) == D("2026-12-01")
    assert bg.previous_ptax_date(D("2026-11-27")) is None               # nothing before: fail -> None


def test_published_as_of_and_token_never_logged(monkeypatch, caplog) -> None:
    seen: list = []
    _fake_urlopen(monkeypatch, json.dumps({"as_of_date": "2026-12-01", "horizons": {}}).encode(), seen)
    assert dg.published_as_of("o/r", "ghs_SECRETTOKEN") == D("2026-12-01")
    assert seen[0].get_header("Authorization") == "Bearer ghs_SECRETTOKEN"
    assert seen[0].full_url == "https://api.github.com/repos/o/r/contents/site_data/latest.json?ref=data"

    seen.clear()
    _fake_urlopen(monkeypatch, b"{}", seen)
    assert dg.published_as_of("o/r", None) is None
    assert seen[0].get_header("Authorization") is None

    caplog.set_level(logging.DEBUG)
    _fake_urlopen(monkeypatch, urllib.error.HTTPError("https://x", 500, "boom", {}, None))
    assert dg.published_as_of("o/r", "ghs_SECRETTOKEN") is None
    assert caplog.records and "ghs_SECRETTOKEN" not in caplog.text


def test_get_404_is_final(monkeypatch) -> None:
    calls: list = []
    _fake_urlopen(monkeypatch, urllib.error.HTTPError("https://x", 404, "nf", {}, None), calls)
    assert dg._get("https://x/y?secret=1") is None and len(calls) == 1


def test_get_retries_transient(monkeypatch) -> None:
    calls: list = []
    _fake_urlopen(monkeypatch, urllib.error.HTTPError("https://x", 503, "busy", {}, None), calls)
    assert dg._get("https://x") is None and len(calls) == dg.RETRIES


# ---------------------------------------------------------------- backfill_gate.gate

@pytest.mark.parametrize("event, ptax, pub, run", [
    ("workflow_dispatch", None, None, True),                      # operator decided
    ("schedule", D("2026-11-30"), D("2026-11-30"), True),         # daily up to date -> backfill runs
    ("schedule", D("2026-11-30"), D("2026-12-01"), True),
    ("schedule", D("2026-11-30"), D("2026-11-27"), False),        # forecast overdue -> yield
    ("schedule", None, D("2026-11-30"), False),                   # unsure -> yield
    ("schedule", D("2026-11-30"), None, False),
])
def test_backfill_gate(event, ptax, pub, run) -> None:
    ok, reason = bg.gate(event, ptax, pub)
    assert ok is run and reason


# ---------------------------------------------------------------- main() and GITHUB_OUTPUT

def _env(monkeypatch, tmp_path: Path, **env: str) -> Path:
    out = tmp_path / "out.txt"
    for k in ("EVENT_NAME", "EVENT_SCHEDULE", "PRIMARY_CRON", "GITHUB_REPOSITORY", "GH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return out


def _boom(*a, **k):
    raise AssertionError("no lookup expected")


def test_daily_main_primary_skips_lookups(monkeypatch, tmp_path: Path, capsys) -> None:
    out = _env(monkeypatch, tmp_path, EVENT_NAME="schedule", EVENT_SCHEDULE=PRIMARY, PRIMARY_CRON=PRIMARY,
               GH_TOKEN="ghs_SECRETTOKEN")
    monkeypatch.setattr(dg, "ptax_last_date", _boom)
    monkeypatch.setattr(dg, "published_as_of", _boom)
    assert dg.main() == 0
    assert out.read_text(encoding="utf-8").startswith("run=true\nreason=")
    assert "ghs_SECRETTOKEN" not in capsys.readouterr().out + (tmp_path / "summary.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("pub, expect", [(D("2026-12-01"), "run=false"), (D("2026-11-30"), "run=true")])
def test_daily_main_backup(monkeypatch, tmp_path: Path, pub, expect) -> None:
    out = _env(monkeypatch, tmp_path, EVENT_NAME="schedule", EVENT_SCHEDULE=BACKUP, PRIMARY_CRON=PRIMARY,
               GITHUB_REPOSITORY="o/r", GH_TOKEN="t")
    monkeypatch.setattr(dg, "ptax_last_date", lambda: D("2026-12-01"))
    monkeypatch.setattr(dg, "published_as_of", lambda repo, tok: pub if (repo, tok) == ("o/r", "t") else None)
    assert dg.main() == 0
    assert out.read_text(encoding="utf-8").splitlines()[0] == expect


def test_daily_main_missing_primary_env_fails_open(monkeypatch, tmp_path: Path) -> None:
    """PRIMARY_CRON unset: a primary run is treated as a backup, which still runs when lookups fail."""
    out = _env(monkeypatch, tmp_path, EVENT_NAME="schedule", EVENT_SCHEDULE=PRIMARY)
    monkeypatch.setattr(dg, "ptax_last_date", lambda: None)
    monkeypatch.setattr(dg, "published_as_of", lambda r, t: None)
    dg.main()
    assert out.read_text(encoding="utf-8").startswith("run=true")


@pytest.mark.parametrize("pub, expect", [(D("2026-11-30"), "run=true"), (D("2026-11-27"), "run=false")])
def test_backfill_main(monkeypatch, tmp_path: Path, pub, expect) -> None:
    out = _env(monkeypatch, tmp_path, EVENT_NAME="schedule", GITHUB_REPOSITORY="o/r")
    monkeypatch.setattr(bg, "previous_ptax_date", lambda today: D("2026-11-30"))
    monkeypatch.setattr(dg, "published_as_of", lambda r, t: pub)
    assert bg.main() == 0
    assert out.read_text(encoding="utf-8").splitlines()[0] == expect


def test_backfill_main_dispatch_no_lookup(monkeypatch, tmp_path: Path) -> None:
    out = _env(monkeypatch, tmp_path, EVENT_NAME="workflow_dispatch")
    monkeypatch.setattr(bg, "previous_ptax_date", _boom)
    monkeypatch.setattr(dg, "published_as_of", _boom)
    bg.main()
    assert out.read_text(encoding="utf-8").startswith("run=true")


def test_gate_scripts_are_stdlib_only() -> None:
    import re

    allowed = set(sys.stdlib_module_names) | {"daily_gate", "__future__"}
    for name in ("daily_gate.py", "backfill_gate.py"):
        src = (SCRIPTS / name).read_text(encoding="utf-8")
        mods = {m.split(".")[0] for m in re.findall(r"^(?:from|import)\s+([\w.]+)", src, re.M)}
        assert mods <= allowed, (name, mods - allowed)


# ---------------------------------------------------------------- workflow wiring

@pytest.mark.parametrize("wf, script, nxt", [(DAILY, "scripts/daily_gate.py", "pipeline"),
                                             (BACKFILL, "scripts/backfill_gate.py", "backfill")])
def test_gate_job_wiring(wf, script, nxt) -> None:
    jobs = wf["jobs"]
    gate = jobs["gate"]
    assert gate["outputs"] == {"run": "${{ steps.gate.outputs.run }}"}
    assert "permissions" not in gate and "concurrency" not in gate and gate["timeout-minutes"] <= 5
    co = next(s for s in gate["steps"] if s.get("uses", "").startswith("actions/checkout"))
    assert co["with"]["persist-credentials"] is False and co["with"]["sparse-checkout-cone-mode"] is False
    assert set(co["with"]["sparse-checkout"].split()) <= {"scripts/daily_gate.py", "scripts/backfill_gate.py"}
    run = next(s for s in gate["steps"] if s.get("id") == "gate")
    assert run["run"] == f"python3 {script}"
    assert "secrets." not in str(gate) and run["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert jobs[nxt]["needs"] == "gate"
    if wf is DAILY:   # fail open: only an explicit run=false skips (a crashed gate leaves the output empty)
        assert jobs[nxt]["if"] == "${{ !cancelled() && needs.gate.outputs.run != 'false' }}"
    else:             # the backfill yields: a crashed gate means no backfill
        assert jobs[nxt]["if"] == "needs.gate.outputs.run == 'true'"


def _eval_daily_pipeline_if(run_output: str, cancelled: bool = False) -> bool:
    """Tiny evaluator for exactly the daily pipeline `if` (asserted verbatim first). It ignores needs.gate.result,
    so a crashed gate (empty output) is treated like run=true."""
    assert DAILY["jobs"]["pipeline"]["if"] == "${{ !cancelled() && needs.gate.outputs.run != 'false' }}"
    return (not cancelled) and run_output != "false"


@pytest.mark.parametrize("out, cancelled, runs", [
    ("true", False, True), ("false", False, False),
    ("", False, True),      # gate crashed (checkout/runner): the pipeline still runs
    ("", True, False), ("true", True, False)])
def test_daily_pipeline_runs_unless_gate_says_false(out, cancelled, runs) -> None:
    assert _eval_daily_pipeline_if(out, cancelled) is runs


def test_daily_publish_cannot_follow_a_skipped_or_failed_decide() -> None:
    """state/green/site come only from the pipeline's `decide` step outputs: a skipped pipeline has empty outputs
    (publish's `== 'true'` is false), and green/site require every core step to be `success`."""
    pipe, pub = DAILY["jobs"]["pipeline"], DAILY["jobs"]["publish"]
    assert pub["needs"] == "pipeline" and pub["if"] == "always() && needs.pipeline.outputs.publish_state == 'true'"
    for k in ("publish_state", "publish_green", "publish_site"):
        assert pipe["outputs"][k] == "${{ steps.decide.outputs.%s }}" % k
    site_steps = [st for st in pub["steps"] if "site_data" in str(st.get("with", "")) or "branch data" in st.get(
        "name", "")]
    assert len(site_steps) == 2
    assert all(st.get("if") == "needs.pipeline.outputs.publish_site == 'true'" for st in site_steps)
    dec = _step(DAILY, "Decide what to publish")["run"]
    assert "state=false; green=false; site=false" in dec
    assert '[ "$PACK" = success ] && state=true' in dec
    assert '[ "$CORE" = success ] && [ "$DBT" = success ] && [ "$ML" = success ]' in dec
    assert '[ "$green" = true ] && [ -f site_data/meta.json ]' in dec


def test_primary_cron_env_matches_first_cron() -> None:
    assert DAILY["env"]["PRIMARY_CRON"] == DAILY["on"]["schedule"][0]["cron"]
    assert _step(DAILY, "Is there a forecast to make?")["env"]["EVENT_SCHEDULE"] == "${{ github.event.schedule }}"


def test_backup_crons_cover_mon_fri_evenings_before_next_ptax() -> None:
    """Each backup (UTC) falls after the primary of the BRT data day D and before 13:00 BRT of D+1 (16:00 UTC)."""
    primary, *backups = DAILY["on"]["schedule"]
    assert primary["cron"].split()[4] == "1-5" and backups
    covered = set()
    for b in backups:
        m, hs, _, _, days = b["cron"].split()
        lo, hi = map(int, days.split("-"))
        for utc_dow in range(lo, hi + 1):          # 0 = Sunday
            for h in map(int, hs.split(",")):
                utc_min = h * 60 + int(m)
                brt_min = utc_min - 180
                brt_dow = utc_dow if brt_min >= 0 else (utc_dow - 1) % 7
                brt_min %= 24 * 60
                data_dow = brt_dow if brt_min >= 19 * 60 else (brt_dow - 1) % 7   # BRT day whose PTAX is newest
                assert data_dow in range(1, 6), (b, utc_dow, h)                     # Mon..Fri data day
                assert brt_min >= 19 * 60 or brt_min + 75 + 15 <= 13 * 60, (b, h)  # ends before next PTAX
                covered.add(data_dow)
    assert covered == {1, 2, 3, 4, 5}


# ---------------------------------------------------------------- CAS publish / restore (fake gh)

M1 = {"created_at_utc": "2026-12-01T23:00:00+00:00", "github_run_id": "1", "files": {"a": {"sha256": "x"}}}
M2 = {**M1, "created_at_utc": "2026-12-02T01:30:00+00:00", "github_run_id": "2"}
A1, A2 = "101 2026-12-01T23:05:00Z", "202 2026-12-02T01:35:00Z"

_FAKE_GH = r"""#!/usr/bin/env bash
echo "$*" >> "$FAKE_LOG"
if [ "$1" = api ]; then           # archive identity: next line of FAKE_ASSETS per call (last one repeats)
  n=$(cat "$FAKE_DIR/n" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$FAKE_DIR/n"
  total=$(wc -l < "$FAKE_ASSETS"); [ "$n" -gt "$total" ] && n=$total
  sed -n "${n}p" "$FAKE_ASSETS"; exit 0
fi
if [ "$1 $2" = "release download" ]; then
  [ -n "$FAKE_FAIL" ] && exit 1
  d=.; p=; while [ $# -gt 0 ]; do [ "$1" = -D ] && d="$2"; [ "$1" = -p ] && p="$2"; shift; done
  mkdir -p "$d"
  if [ "$p" = state_manifest.json ]; then [ -f "$FAKE_MANIFEST" ] || exit 1; cp "$FAKE_MANIFEST" "$d/$p"
  else echo tar > "$d/$p"; fi
  exit 0
fi
if [ "$1 $2" = "release upload" ]; then echo "$*" >> "$FAKE_UPLOADS"; exit 0; fi
exit 2
"""


def _run_with_fake_gh(tmp_path: Path, script: str, cwd: Path, assets: list[str], release_manifest: dict | None,
                      fail_download: bool = False, extra_env: dict | None = None):
    bash = _bash()
    if not bash:
        pytest.skip("bash not available")
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "gh").write_text(_FAKE_GH, encoding="utf-8", newline="\n")
    (tmp_path / "assets.txt").write_text("".join(a + "\n" for a in assets), encoding="utf-8", newline="\n")
    rel = tmp_path / "release_manifest.json"
    if release_manifest is not None:
        rel.write_text(json.dumps(release_manifest, indent=1), encoding="utf-8")
    py = Path(sys.executable).as_posix()
    env = {**os.environ, "STATE_TAG": "data-latest", "GITHUB_REPOSITORY": "o/r", "GH_TOKEN": "ghs_SECRETTOKEN",
           "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), "FAKE_LOG": str(tmp_path / "gh.log"),
           "FAKE_DIR": str(fake), "FAKE_ASSETS": str(tmp_path / "assets.txt"), "FAKE_MANIFEST": str(rel),
           "FAKE_UPLOADS": str(tmp_path / "uploads.txt"), "FAKE_FAIL": "1" if fail_download else "",
           **(extra_env or {})}
    # Shell functions win over PATH lookup, so the real gh / python3 can never be reached (no network, no token).
    fb = fake.as_posix()
    script = (f'gh() {{ bash "{fb}/gh" "$@"; }}\npython3() {{ "{py}" "$@"; }}\n'
              'type gh | grep -q function || exit 99\n' + script)
    assert script.splitlines()[0].startswith("gh() {")
    res = subprocess.run([bash, "-e", "-c", script], cwd=cwd, env=env, capture_output=True, text=True, timeout=60)
    up = tmp_path / "uploads.txt"
    uploads = up.read_text(encoding="utf-8").splitlines() if up.exists() else []
    log = (tmp_path / "gh.log").read_text(encoding="utf-8") if (tmp_path / "gh.log").exists() else ""
    assert "ghs_SECRETTOKEN" not in res.stdout + res.stderr + log
    return res, uploads


def _cas(tmp_path: Path, release_manifest: dict | None, restored: dict, now_asset: str = A1,
         restored_asset: str = A1, fail_download: bool = False):
    work = tmp_path / "w"
    (work / "out").mkdir(parents=True)
    (work / "base").mkdir()
    (work / "out" / "radar_state.tar.gz").write_bytes(b"tar")
    (work / "out" / "state_manifest.json").write_text("{}", encoding="utf-8")
    (work / "base" / "state_manifest.json").write_text(json.dumps(restored, indent=1), encoding="utf-8")
    (work / "base" / "restored_asset.txt").write_text(restored_asset + "\n", encoding="utf-8", newline="\n")
    return _run_with_fake_gh(tmp_path, _step(BACKFILL, "Publish state")["run"], work, [now_asset],
                             release_manifest, fail_download)


def _uploaded_in_order(uploads: list[str]) -> bool:
    return (len(uploads) == 2 and "out/radar_state.tar.gz" in uploads[0] and "state_manifest" not in uploads[0]
            and "out/state_manifest.json" in uploads[1] and "radar_state" not in uploads[1]
            and all("--clobber" in u for u in uploads))


def test_cas_uploads_when_release_unchanged(tmp_path: Path) -> None:
    res, uploads = _cas(tmp_path, M1, M1)
    assert res.returncode == 0 and _uploaded_in_order(uploads), (res.stderr, uploads)


@pytest.mark.parametrize("manifest, asset", [
    (M2, A1),   # manifest changed
    (M1, A2),   # a daily died between the archive and the manifest: same manifest, new archive
    (M1, ""),   # archive missing from the release
    (M2, A2)])  # a daily published both
def test_cas_skips_when_release_changed(tmp_path: Path, manifest, asset) -> None:
    res, uploads = _cas(tmp_path, manifest, M1, now_asset=asset)
    assert res.returncode == 0 and uploads == [], (res.stderr, uploads)
    assert "::warning::" in res.stdout
    assert "NÃO publicado" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_cas_download_failure_never_uploads(tmp_path: Path) -> None:
    res, uploads = _cas(tmp_path, M1, M1, fail_download=True)
    assert res.returncode != 0 and uploads == []


def test_cas_key_order_and_whitespace_do_not_matter(tmp_path: Path) -> None:
    res, uploads = _cas(tmp_path, dict(reversed(list(M1.items()))), M1)
    assert res.returncode == 0 and _uploaded_in_order(uploads)


def test_cas_step_shape() -> None:
    run = _step(BACKFILL, "Publish state")["run"]
    assert run.index("release download") < run.index("release upload")
    assert run.index("gh api") < run.index("release upload")
    assert "-p state_manifest.json" in run and "base/state_manifest.json" in run and "base/restored_asset.txt" in run
    up = _step(BACKFILL, "Upload what was restored")
    assert up["with"]["name"] == "restored-manifest"
    assert up["with"]["path"].splitlines() == ["${{ runner.temp }}/cas/state_manifest.json",
                                          "${{ runner.temp }}/cas/restored_asset.txt"]
    dl = [s for s in BACKFILL["jobs"]["publish"]["steps"] if s.get("uses", "").startswith("actions/download")]
    assert {s["with"]["name"]: s["with"]["path"] for s in dl} == {"state": "out", "restored-manifest": "base"}


def _restore(tmp_path: Path, assets: list[str], fail_download: bool = False):
    script = _step(BACKFILL, "Restore state")["run"]
    cut = script.index("python scripts/state.py unpack")
    script = script[:cut] + "echo RESTORE_OK\n"     # unpack/verify are covered by test_state.py
    return _run_with_fake_gh(tmp_path, script, tmp_path, assets, M1, fail_download,
                             {"RUNNER_TEMP": str(tmp_path / "rt")})


def test_restore_records_asset_identity_and_release_manifest(tmp_path: Path) -> None:
    res, uploads = _restore(tmp_path, [A1, A1])
    assert res.returncode == 0 and "RESTORE_OK" in res.stdout, res.stderr
    cas = tmp_path / "rt" / "cas"
    assert (cas / "restored_asset.txt").read_text(encoding="utf-8").strip() == A1
    assert json.loads((cas / "state_manifest.json").read_text(encoding="utf-8")) == M1
    assert (tmp_path / "rt" / "state" / "radar_state.tar.gz").exists() and uploads == []


@pytest.mark.parametrize("assets", [[A1, A2], ["", A1], ["", ""], [A1, ""]])
def test_restore_fails_if_archive_changed_or_missing(tmp_path: Path, assets) -> None:
    res, _ = _restore(tmp_path, assets)
    assert res.returncode != 0 and "RESTORE_OK" not in res.stdout
    assert not (tmp_path / "rt" / "cas" / "restored_asset.txt").exists()


def test_restore_download_failure_is_an_error(tmp_path: Path) -> None:
    res, _ = _restore(tmp_path, [A1, A1], fail_download=True)
    assert res.returncode != 0 and "::error::" in res.stdout


@pytest.mark.parametrize("green", ["true", "false"])
def test_daily_publish_uploads_archives_first_manifest_last(tmp_path: Path, green: str) -> None:
    """daily.yml: tar (+ green, only when GREEN=true) in one call, state_manifest.json alone and last."""
    work = tmp_path / "w" / "out"
    work.mkdir(parents=True)
    (work / "radar_state.tar.gz").write_bytes(b"tar")
    (work / "state_manifest.json").write_text("{}", encoding="utf-8")
    res, uploads = _run_with_fake_gh(tmp_path, _step(DAILY, "Publish state")["run"], tmp_path / "w", [A1], M1,
                                     extra_env={"GREEN": green})
    assert res.returncode == 0 and len(uploads) == 2, (res.stderr, uploads)
    assert "out/radar_state.tar.gz" in uploads[0] and "state_manifest" not in uploads[0]
    assert ("out/radar_state_green.tar.gz" in uploads[0]) is (green == "true")
    assert "out/state_manifest.json" in uploads[1] and "radar_state" not in uploads[1]
    assert all("--clobber" in u for u in uploads)
