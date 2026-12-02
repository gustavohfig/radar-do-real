"""Static checks of .github/workflows/*.yml and a simulation of the publishing decision of daily.yml (no network).

The `decide` and `Fail the run` steps are plain bash fed only through `env`, so they are executed here with
every combination of step outcomes that matters.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WF = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _load(name: str) -> dict:
    data = yaml.safe_load((WF / name).read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # YAML 1.1 reads `on:` as True
    return data


DAILY = _load("daily.yml")
CI = _load("ci.yml")
KEEPALIVE = _load("keepalive.yml")
BACKFILL = _load("backfill_gdelt.yml")
ALL = (DAILY, CI, KEEPALIVE, BACKFILL)


def _steps(wf: dict):
    for job_id, job in wf["jobs"].items():
        for step in job.get("steps", []):
            yield job_id, step


def _step(wf: dict, name_prefix: str) -> dict:
    return next(s for _, s in _steps(wf) if s.get("name", "").startswith(name_prefix))


def _bash() -> str | None:
    for cand in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
        if os.name == "nt" and Path(cand).exists():
            return cand
    found = shutil.which("bash")
    if found and "system32" in found.lower():  # WSL launcher, not a usable bash here
        return None
    return found


# --- static security checks ----------------------------------------------------------------------------------

@pytest.mark.parametrize("wf_name", ["daily.yml", "ci.yml", "keepalive.yml", "backfill_gdelt.yml"])
def test_secrets_only_in_step_env(wf_name: str) -> None:
    wf = _load(wf_name)
    for job_id, job in wf["jobs"].items():
        assert "secrets." not in str(job.get("env", {})), f"{job_id}: secret in job env"
        for step in job.get("steps", []):
            assert "secrets." not in step.get("run", ""), f"{step.get('name')}: secret interpolated in run"
            assert "secrets." not in str(step.get("with", {})), f"{step.get('name')}: secret in with"
    assert "secrets." not in str(wf.get("env", {}))


def test_no_event_payload_interpolated_in_shell() -> None:
    for wf in ALL:
        for _, step in _steps(wf):
            assert "github.event" not in step.get("run", ""), step.get("name")


def test_no_expression_inside_run_scripts() -> None:
    offenders = [s.get("name") for wf in ALL for _, s in _steps(wf) if "${{" in s.get("run", "")]
    assert offenders == []


def test_permissions_minimal() -> None:
    assert DAILY["permissions"] == {"contents": "read"}
    assert CI["permissions"] == {"contents": "read"}
    jobs = DAILY["jobs"]
    assert "permissions" not in jobs["pipeline"]
    assert jobs["publish"]["permissions"] == {"contents": "write"}
    assert "secrets." not in str(jobs["publish"])


def test_ci_triggers_have_no_secrets_and_no_pull_request_target() -> None:
    assert "pull_request_target" not in CI["on"] and "pull_request_target" not in DAILY["on"]
    assert "pull_request" in CI["on"]
    assert not re.search(r"\$\{\{\s*secrets", (WF / "ci.yml").read_text(encoding="utf-8"))


def test_ci_runs_pytest_and_dbt_parse_with_dev_requirements() -> None:
    runs = " | ".join(s.get("run", "") for _, s in _steps(CI))
    assert "requirements-dev.txt" in runs and "pytest" in runs and "dbt.cli.main parse" in runs


def test_nothing_prints_env_files() -> None:
    for wf in (DAILY, CI):
        for _, step in _steps(wf):
            run = step.get("run", "")
            assert not re.search(r"\b(cat|type|printenv|env)\b[^\n|]*(\.env\b|$)", run, re.M), step.get("name")


def test_debug_artifact_has_no_state_or_env() -> None:
    paths = _step(DAILY, "Upload debug")["with"]["path"]
    assert ".env" not in paths and ".duckdb" not in paths and "llm_cache" not in paths


def test_only_publish_job_pushes_and_only_to_data_branch() -> None:
    for job_id, step in _steps(DAILY):
        run = step.get("run", "")
        if "git push" in run or "release upload" in run:
            assert job_id == "publish"
        for line in run.splitlines():
            if "git push" in line:
                assert "HEAD:refs/heads/data" in line


def test_schedule_concurrency_and_timeouts() -> None:
    # primary (always runs: fred_first_seen needs the weekday download) + backups gated by scripts/daily_gate.py
    assert DAILY["on"]["schedule"] == [{"cron": "17 22 * * 1-5"}, {"cron": "17 1,4,7,10,13 * * 2-6"}]
    assert DAILY["env"]["PRIMARY_CRON"] == DAILY["on"]["schedule"][0]["cron"]
    assert DAILY["concurrency"] == {"group": "daily-pipeline", "cancel-in-progress": False}
    assert all("timeout-minutes" in j for j in DAILY["jobs"].values())
    assert "timeout-minutes" in CI["jobs"]["test"]


def test_action_versions() -> None:
    uses = {s["uses"] for wf in (DAILY, CI) for _, s in _steps(wf) if "uses" in s}
    assert uses == {"actions/checkout@v7", "actions/setup-python@v7", "actions/upload-artifact@v7",
                    "actions/download-artifact@v8"}


# --- publishing decision (bash simulation) -------------------------------------------------------------------

def _run_decide(tmp_path: Path, *, skip: str = "false", meta: bool = True, **outcomes: str) -> dict[str, str]:
    bash = _bash()
    if not bash:
        pytest.skip("bash not available")
    work = tmp_path / "w"
    (work / "site_data").mkdir(parents=True)
    if meta:
        (work / "site_data" / "meta.json").write_text("{}", encoding="utf-8")
    out, summary = work / "out.txt", work / "summary.md"
    env = {**os.environ, "SKIP": skip, "GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": str(summary)}
    defaults = dict(CORE="success", NEWS="success", DBT="success", CLASSIFY="success", ML="success",
                    EXPORT="success", PACK="success")
    env.update({**defaults, **outcomes})
    script = _step(DAILY, "Decide what to publish")["run"]
    subprocess.run([bash, "-e", "-c", script], cwd=work, env=env, check=True, capture_output=True, timeout=60)
    return dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").split())


def _run_fail_step(tmp_path: Path, **outcomes: str) -> int:
    bash = _bash()
    if not bash:
        pytest.skip("bash not available")
    env = {**os.environ, **dict(CORE="success", DBT="success", ML="success", EXPORT="success", PACK="success"),
           **outcomes}
    script = _step(DAILY, "Fail the run")["run"]
    return subprocess.run([bash, "-e", "-c", script], cwd=tmp_path, env=env, capture_output=True,
                          timeout=60).returncode


def _flags(d: dict[str, str]) -> tuple[str, str, str]:
    return d["publish_state"], d["publish_green"], d["publish_site"]


def test_all_green_advances_everything(tmp_path: Path) -> None:
    assert _flags(_run_decide(tmp_path)) == ("true", "true", "true")
    assert _run_fail_step(tmp_path) == 0


def test_optional_steps_failing_keep_everything_green(tmp_path: Path) -> None:
    assert _flags(_run_decide(tmp_path, NEWS="failure", CLASSIFY="failure")) == ("true", "true", "true")


def test_restore_failed_publishes_nothing(tmp_path: Path) -> None:
    # restore has no continue-on-error: later steps are skipped and pack is skipped by its `if`
    d = _run_decide(tmp_path, CORE="skipped", NEWS="skipped", DBT="skipped", CLASSIFY="", ML="", EXPORT="",
                    PACK="", meta=False)
    assert _flags(d) == ("false", "false", "false")
    assert _run_fail_step(tmp_path, CORE="skipped", DBT="skipped", ML="", EXPORT="", PACK="") == 1


@pytest.mark.parametrize("failed", [dict(DBT="failure", ML="skipped", EXPORT="skipped"),
                                    dict(ML="failure", EXPORT="skipped"),
                                    dict(EXPORT="failure")])
def test_required_step_failed_state_only(tmp_path: Path, failed: dict[str, str]) -> None:
    # meta.json left over from the previous dashboard (fetched from branch data) must not matter
    assert _flags(_run_decide(tmp_path, **failed)) == ("true", "false", "false")
    assert _run_fail_step(tmp_path, **failed) == 1


def test_pack_failed_publishes_nothing_and_run_red(tmp_path: Path) -> None:
    d = _run_decide(tmp_path, DBT="failure", ML="skipped", EXPORT="skipped", PACK="failure", meta=False)
    assert _flags(d) == ("false", "false", "false")
    assert _run_fail_step(tmp_path, PACK="failure") == 1


def test_skip_publish_blocks_everything(tmp_path: Path) -> None:
    assert _flags(_run_decide(tmp_path, skip="true")) == ("false", "false", "false")


def test_core_ingestion_failed_does_not_publish_dashboard(tmp_path: Path) -> None:
    d = _run_decide(tmp_path, CORE="failure")
    assert _flags(d) == ("true", "false", "false")


def test_core_ingestion_failed_makes_run_red(tmp_path: Path) -> None:
    assert _run_fail_step(tmp_path, CORE="failure") == 1
    assert _flags(_run_decide(tmp_path, CORE="failure"))[:2] == ("true", "false")


# --- fixes of the re-review ----------------------------------------------------------------------------------

def test_pipeline_checkout_does_not_persist_token() -> None:
    checkout = next(s for s in DAILY["jobs"]["pipeline"]["steps"] if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False


def test_keepalive_minimal_permissions_no_secrets_no_inputs() -> None:
    assert KEEPALIVE["permissions"] == {"contents": "read"}
    (job,) = KEEPALIVE["jobs"].values()
    assert job["permissions"] == {"actions": "write"}
    assert "timeout-minutes" in job
    assert KEEPALIVE["on"]["workflow_dispatch"] in (None, {}) or "inputs" not in KEEPALIVE["on"]["workflow_dispatch"]
    text = (WF / "keepalive.yml").read_text(encoding="utf-8")
    assert not re.search(r"\$\{\{\s*secrets", text)
    run = job["steps"][0]["run"]
    assert "actions/workflows/daily.yml/enable" in run and "-X PUT" in run
    assert "git push" not in text and "contents: write" not in text


def _run_gdelt_guard(tmp_path: Path, value: str) -> subprocess.CompletedProcess:
    bash = _bash()
    if not bash:
        pytest.skip("bash not available")
    step = _step(DAILY, "Ingest news")
    assert step["env"]["GDELT_MINUTES"] == "${{ inputs.gdelt_minutes || '8' }}"
    script = step["run"].replace("python -m ingestion.run_all", "echo RUN_ALL")
    env = {**os.environ, "GDELT_MINUTES": value}
    return subprocess.run([bash, "-e", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=60)


@pytest.mark.parametrize("value", ["8", "3.5", "15"])
def test_gdelt_minutes_valid_values_pass(tmp_path: Path, value: str) -> None:
    res = _run_gdelt_guard(tmp_path, value)
    assert res.returncode == 0 and f"--gdelt-max-minutes {value}" in res.stdout


@pytest.mark.parametrize("value", ['8"; touch pwned; echo "', "8; touch pwned", "$(touch pwned)", "`touch pwned`",
                                   "-1", "8 --only fred", "", "1e3", "8\ntouch pwned"])
def test_gdelt_minutes_injection_rejected(tmp_path: Path, value: str) -> None:
    res = _run_gdelt_guard(tmp_path, value)
    assert res.returncode == 1 and "RUN_ALL" not in res.stdout
    assert not (tmp_path / "pwned").exists()


def test_dashboard_layout_matches_app_url() -> None:
    app = (WF.parents[1] / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    url = re.search(r'DEFAULT_DATA_URL\s*=\s*"([^"]+)"', app).group(1)
    assert url.endswith("/radar-do-real/data/site_data")
    publish = DAILY["jobs"]["publish"]["steps"]
    dl = next(s for s in publish if s.get("uses", "").startswith("actions/download-artifact")
              and s["with"]["name"] == "site_data")
    assert dl["with"]["path"] == "pub/site_data"
    push = _step(DAILY, "Publish dashboard data")["run"]
    assert "cd pub" in push and "HEAD:refs/heads/data" in push
    fetch = _step(DAILY, "Fetch previous dashboard data")["run"]
    assert "git archive FETCH_HEAD site_data" in fetch and "ls-remote --exit-code" in fetch


def test_fetch_previous_layout_roundtrip(tmp_path: Path) -> None:
    """Publish-side tree (pub/site_data/*) restored by the fetch side lands in ./site_data/ (local git only)."""
    bash = _bash()
    if not bash or not shutil.which("git"):
        pytest.skip("bash/git not available")
    origin = tmp_path / "pub"
    (origin / "site_data").mkdir(parents=True)
    (origin / "site_data" / "meta.json").write_text('{"x": 1}', encoding="utf-8")
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=data"]
    subprocess.run(g + ["init", "-q"], cwd=origin, check=True)
    subprocess.run(g + ["add", "-A"], cwd=origin, check=True)
    subprocess.run(g + ["commit", "-q", "-m", "x"], cwd=origin, check=True)
    work = tmp_path / "work"
    work.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=work, check=True)
    subprocess.run(["git", "remote", "add", "origin", origin.as_posix()], cwd=work, check=True)
    script = _step(DAILY, "Fetch previous dashboard data")["run"]
    res = subprocess.run([bash, "-e", "-c", script], cwd=work, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert (work / "site_data" / "meta.json").read_text(encoding="utf-8") == '{"x": 1}'
    # no branch yet: rc 2 -> first publication, still success
    subprocess.run(["git", "remote", "set-url", "origin", (tmp_path / "empty.git").as_posix()], cwd=work, check=True)
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "empty.git")], check=True)
    res = subprocess.run([bash, "-e", "-c", script], cwd=work, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and "Branch data ainda n" in res.stdout
    # unreachable remote: must fail, not pretend to be the first publication
    subprocess.run(["git", "remote", "set-url", "origin", (tmp_path / "nope.git").as_posix()], cwd=work, check=True)
    res = subprocess.run([bash, "-e", "-c", script], cwd=work, capture_output=True, text=True, timeout=60)
    assert res.returncode == 1


# --- backfill_gdelt.yml (temporary GDELT article backfill) ---------------------------------------------------

def _run_backfill_step(tmp_path: Path, name: str, env: dict[str, str], replace: tuple = ()) -> tuple[int, str, str]:
    bash = _bash()
    if not bash:
        pytest.skip("bash not available")
    script = _step(BACKFILL, name)["run"]
    for a, b in replace:
        assert a in script, a
        script = script.replace(a, b)
    out = tmp_path / "gh_output"
    out.write_text("", encoding="utf-8")
    full = {**os.environ, "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(out),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), "BACKFILL_SINCE": "2024-01-01", **env}
    # GitHub's default shell is `bash -e {0}` (no pipefail): simulate exactly that
    res = subprocess.run([bash, "-e", "-c", script], cwd=tmp_path, env=full, capture_output=True, text=True,
                         timeout=60)
    return res.returncode, out.read_text(encoding="utf-8"), res.stdout


def test_backfill_shares_the_daily_concurrency_group() -> None:
    """Job-level group with the same name as daily.yml's workflow-level group; the gate stays outside it."""
    assert "concurrency" not in BACKFILL
    jobs = BACKFILL["jobs"]
    for job in ("backfill", "publish"):
        assert jobs[job]["concurrency"] == DAILY["concurrency"] == {"group": "daily-pipeline",
                                                                     "cancel-in-progress": False}
    assert "concurrency" not in jobs["gate"]


def test_backfill_security_parity_with_daily() -> None:
    assert BACKFILL["permissions"] == {"contents": "read"}
    jobs = BACKFILL["jobs"]
    assert set(jobs) == {"gate", "backfill", "publish"}
    assert "permissions" not in jobs["backfill"] and "permissions" not in jobs["gate"]
    assert jobs["publish"]["permissions"] == {"contents": "write"}
    checkout = next(s for s in jobs["backfill"]["steps"] if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False
    assert all("timeout-minutes" in j for j in jobs.values())
    assert jobs["backfill"]["timeout-minutes"] >= 55 + 5  # max_minutes cap + install/restore/pack
    uses = {s["uses"] for _, s in _steps(BACKFILL) if "uses" in s}
    daily_uses = {s["uses"] for _, s in _steps(DAILY) if "uses" in s}
    assert uses <= daily_uses
    assert not re.search(r"\$\{\{\s*secrets", (WF / "backfill_gdelt.yml").read_text(encoding="utf-8"))


def test_backfill_schedule_far_from_daily() -> None:
    """Backfill starts after the last daily backup has finished and after 16:00 UTC (PTAX of the day), and its
    worst case (backfill + publish timeouts) ends before the primary daily at 22:17 UTC."""
    (cron,) = BACKFILL["on"]["schedule"]
    minute, hours, *_ = cron["cron"].split()
    starts = [int(h) * 60 + int(minute) for h in hours.split(",")]
    primary = DAILY["on"]["schedule"][0]["cron"].split()
    daily = int(primary[1]) * 60 + int(primary[0])
    bm, bhs, *_ = DAILY["on"]["schedule"][1]["cron"].split()
    last_backup_end = max(int(h) for h in bhs.split(",")) * 60 + int(bm)         + DAILY["jobs"]["pipeline"]["timeout-minutes"] + DAILY["jobs"]["publish"]["timeout-minutes"]
    assert last_backup_end <= 16 * 60, "last daily backup may still run when the PTAX of the day is out"
    worst = BACKFILL["jobs"]["backfill"]["timeout-minutes"] + BACKFILL["jobs"]["publish"]["timeout-minutes"]
    for s in starts:
        assert s >= max(16 * 60, last_backup_end), f"backfill at {s // 60:02d}:{s % 60:02d} UTC overlaps backups"
        assert s + worst + 60 <= daily, f"backfill at {s // 60:02d}:{s % 60:02d} UTC too close to the daily run"


def test_backfill_publishes_only_latest_state_never_green_or_dashboard() -> None:
    text = "\n".join(s.get("run", "") for _, s in _steps(BACKFILL))
    assert "radar_state_green" not in text
    assert "git push" not in text and "refs/heads/data" not in text
    upload = _step(BACKFILL, "Publish state")["run"]
    ups = [ln.strip() for ln in upload.splitlines() if ln.strip().startswith("gh release upload")]
    assert len(ups) == 2 and all("--clobber" in u for u in ups)
    assert "out/radar_state.tar.gz" in ups[0] and "state_manifest" not in ups[0]   # archive first
    assert "out/state_manifest.json" in ups[1] and "radar_state" not in ups[1]     # manifest last, alone
    daily = _step(DAILY, "Publish state")["run"]
    dups = [ln.strip() for ln in daily.splitlines() if ln.strip().startswith("gh release upload")]
    assert len(dups) == 2 and "$files" in dups[0] and "state_manifest" not in dups[0]
    assert "out/state_manifest.json" in dups[1] and "radar_state" not in dups[1]
    first = daily.index(dups[0])
    assert daily.index('files="$files out/radar_state_green.tar.gz"') < first < daily.index(dups[1])
    assert all("state_manifest" not in ln for ln in daily.splitlines() if ln.strip().startswith("files="))
    restore = _step(BACKFILL, "Restore state")["run"]
    assert "-p radar_state.tar.gz" in restore and "verify" in restore
    pack = _step(BACKFILL, "Verify and pack")["run"]
    assert '--baseline "$RUNNER_TEMP/restored_manifest.json"' in pack and "--checkpoint" in pack


@pytest.mark.parametrize("flag, expect", [("true", (0, "done=true")), ("false", (0, "done=false")),
                                          ("garbage", (1, "")), (None, (1, ""))])
def test_backfill_check_step_parses_done(tmp_path: Path, flag: str | None, expect: tuple) -> None:
    fake = ('echo "backfill query=x done=y"; echo "backfill_done=' + flag + '"') if flag else "exit 3"
    rc, out, _ = _run_backfill_step(tmp_path, "Backfill already done?", {}, (
        ('python -m ingestion.news_gdelt --check-backfill --backfill-since "$BACKFILL_SINCE"', fake),))
    assert (rc, out.strip()) == expect  # a crashing check (even behind `| tee`) is an error, not "false"


@pytest.mark.parametrize("value, ok", [("50", True), ("1", True), ("55", True), ("12.5", True), ("0", False),
                                       ("0.5", False), ("56", False), ("55.1", False), ("", False), ("-5", False),
                                       ("5; touch pwned", False), ("$(touch pwned)", False), ("50\ntouch pwned", False),
                                       ('5" ; touch pwned ; echo "', False)])
def test_backfill_max_minutes_validated(tmp_path: Path, value: str, ok: bool) -> None:
    step = _step(BACKFILL, "GDELT article backfill")
    assert step["env"]["MAX_MINUTES"] == "${{ inputs.max_minutes || '50' }}"
    rc, _, stdout = _run_backfill_step(tmp_path, "GDELT article backfill", {"MAX_MINUTES": value},
                                       (("python -m ingestion.news_gdelt", "echo GDELT"),))
    assert (rc == 0) is ok
    assert ("GDELT" in stdout) is ok
    assert not (tmp_path / "pwned").exists()


@pytest.mark.parametrize("env, expect", [
    (dict(PACK="success", SKIP="false"), "true"),
    (dict(PACK="failure", SKIP="false"), "false"),   # verify failed: nothing published
    (dict(PACK="", SKIP="false"), "false"),          # restore failed / already done: pack skipped
    (dict(PACK="skipped", SKIP="false"), "false"),
    (dict(PACK="success", SKIP="true"), "false"),
])
def test_backfill_decide(tmp_path: Path, env: dict[str, str], expect: str) -> None:
    rc, out, _ = _run_backfill_step(tmp_path, "Decide what to publish", {"DONE": "false", "GDELT": "success", **env})
    assert rc == 0 and out.strip() == f"publish_state={expect}"


@pytest.mark.parametrize("env, expect_rc", [
    (dict(DONE="true", GDELT="", PACK=""), 0),                  # self-stop: green no-op
    (dict(DONE="false", GDELT="success", PACK="success"), 0),   # 429 / deadline = exit 0 = green
    (dict(DONE="false", GDELT="failure", PACK="success"), 1),   # real error: red, state still published
    (dict(DONE="false", GDELT="success", PACK="failure"), 1),   # verify failed: red, nothing published
    (dict(DONE="", GDELT="", PACK=""), 1),                      # restore or check failed
])
def test_backfill_fail_step(tmp_path: Path, env: dict[str, str], expect_rc: int) -> None:
    rc, _, _ = _run_backfill_step(tmp_path, "Fail the run", env)
    assert rc == expect_rc


def test_backfill_job_conditions() -> None:
    gd = _step(BACKFILL, "GDELT article backfill")
    assert gd["if"] == "steps.check.outputs.done == 'false'" and gd["continue-on-error"] is True
    pack = _step(BACKFILL, "Verify and pack")
    assert "always()" in pack["if"] and "steps.gdelt.outcome != 'skipped'" in pack["if"]
    assert BACKFILL["jobs"]["publish"]["if"] == "always() && needs.backfill.outputs.publish_state == 'true'"
    assert BACKFILL["jobs"]["publish"]["needs"] == "backfill"
