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
ALL = (DAILY, CI, KEEPALIVE)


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

@pytest.mark.parametrize("wf_name", ["daily.yml", "ci.yml", "keepalive.yml"])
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
    assert DAILY["on"]["schedule"] == [{"cron": "17 22 * * 1-5"}]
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
