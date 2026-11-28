"""Pack, unpack and verify the pipeline state persisted between GitHub Actions runs.

The runner is ephemeral, so the state lives as assets of a fixed GitHub Release (tag `data-latest`):

* `radar_state.tar.gz`      : the state published by the last run that did not corrupt the database
* `radar_state_green.tar.gz`: the state of the last run in which EVERY step passed (rollback point)
* `state_manifest.json`     : manifest of `radar_state.tar.gz` (also inside the archive)

What goes in the archive (paths relative to the project root):

* `data/radar.duckdb`                 bronze, silver, gold, enrichment and forecast schemas
* `data/llm_cache/llm_cache.sqlite`   LLM response cache + call_log (the Gemini daily budget is counted there)
* `data/ml/metrics_latest.json`       backtest metrics (uncertainty caveat of the explanation, dashboard)
* `state_manifest.json`               sizes, sha256, row counts of the append-only schemas, gold max date

The bronze JSON files (`data/bronze/`) are NOT persisted (see docs/automation.md): the DuckDB tables are the
official lineage and every ingestion is incremental from the tables, not from the files.

Usage:
    python scripts/state.py pack   --out state.tar.gz [--checkpoint] [--root .]
    python scripts/state.py unpack state.tar.gz [--root .] [--force]
    python scripts/state.py verify [--baseline restored_manifest.json] [--root .]
    python scripts/state.py manifest [--root .]          # print the manifest of the current state
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("scripts.state")

ROOT = Path(__file__).resolve().parents[1]
DB_REL = "data/radar.duckdb"
REQUIRED = (DB_REL,)
OPTIONAL = ("data/llm_cache/llm_cache.sqlite", "data/ml/metrics_latest.json")
MANIFEST_NAME = "state_manifest.json"
# Schemas whose tables only grow (insert / upsert / insert-or-replace). silver and gold are rebuilt by dbt and
# may legitimately shrink, so they are not compared.
APPEND_ONLY_SCHEMAS = ("bronze", "enrichment", "forecast")
MANIFEST_VERSION = 1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(root: Path) -> str | None:
    if not (root / ".git").exists():  # do not pick up the sha of an enclosing repository
        return None
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def checkpoint(db: Path) -> None:
    """Merge the WAL into the database file (needs exclusive access: no other process may hold the file)."""
    import duckdb

    con = duckdb.connect(str(db))
    try:
        con.execute("CHECKPOINT")
    finally:
        con.close()


def db_facts(db: Path) -> dict[str, object]:
    """Row counts of the append-only schemas and the last gold date (read-only connection)."""
    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    try:
        tables = con.execute(
            "SELECT schema_name, table_name FROM duckdb_tables() WHERE schema_name IN "
            f"({', '.join('?' for _ in APPEND_ONLY_SCHEMAS)}) ORDER BY 1, 2", list(APPEND_ONLY_SCHEMAS)
        ).fetchall()
        counts = {f"{s}.{t}": con.execute(f'SELECT count(*) FROM "{s}"."{t}"').fetchall()[0][0] for s, t in tables}
        has_gold = con.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE schema_name = 'gold' AND table_name = 'features_daily'"
        ).fetchall()[0][0]
        gold_max = None
        if has_gold:
            value = con.execute("SELECT max(date) FROM gold.features_daily").fetchall()[0][0]
            gold_max = value.isoformat() if value is not None else None
        version = con.execute("SELECT version()").fetchall()[0][0]
    finally:
        con.close()
    return {"table_counts": counts, "gold_max_date": gold_max, "duckdb_version": version}


def build_manifest(root: Path) -> dict[str, object]:
    """Manifest of the state files currently under `root`."""
    files: dict[str, dict[str, object]] = {}
    for rel in REQUIRED + OPTIONAL:
        path = root / rel
        if path.is_file():
            files[rel] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        elif rel in REQUIRED:
            raise FileNotFoundError(f"required state file missing: {path}")
    return {
        "manifest_version": MANIFEST_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": os.environ.get("GITHUB_SHA") or _git_sha(root),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "files": files,
        **db_facts(root / DB_REL),
    }


def pack(root: Path, out: Path, do_checkpoint: bool) -> dict[str, object]:
    """Write `out` (tar.gz) with the state files and the manifest; return the manifest."""
    db = root / DB_REL
    wal = db.with_name(db.name + ".wal")
    if do_checkpoint:
        checkpoint(db)
    if wal.exists() and wal.stat().st_size > 0:
        raise RuntimeError(f"{wal} exists: a writer is still open or the last one crashed; run with --checkpoint")
    manifest = build_manifest(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        mpath = Path(tmp) / MANIFEST_NAME
        mpath.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        partial = out.with_name(out.name + ".partial")
        with tarfile.open(partial, "w:gz", compresslevel=6) as tar:
            tar.add(mpath, arcname=MANIFEST_NAME)
            for rel in manifest["files"]:  # type: ignore[union-attr]
                tar.add(root / rel, arcname=rel)
        partial.replace(out)
    return manifest


def unpack(archive: Path, root: Path, force: bool) -> dict[str, object]:
    """Extract the state into `root` and return the manifest.

    Everything is extracted into a temporary folder under `root` first; only after every file matches the
    manifest (which must list exactly the extracted files) are they moved into place. Existing state files, or a
    leftover `radar.duckdb.wal` (it belongs to another database), are refused unless `force`, which overwrites
    the files and deletes the stale WAL.
    """
    allowed = {MANIFEST_NAME, *REQUIRED, *OPTIONAL}
    wal_rel = DB_REL + ".wal"
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        names = {m.name for m in members}
        unexpected = names - allowed
        if unexpected or not all(m.isfile() for m in members):
            raise RuntimeError(f"unexpected entries in {archive}: {sorted(unexpected) or 'non-regular files'}")
        if MANIFEST_NAME not in names or DB_REL not in names:
            raise RuntimeError(f"{archive} has no {MANIFEST_NAME} or no {DB_REL}")
        manifest = json.loads(tar.extractfile(MANIFEST_NAME).read().decode("utf-8"))  # type: ignore[union-attr]
        listed = set(manifest.get("files", {}))
        if listed != names - {MANIFEST_NAME}:
            raise RuntimeError(f"manifest does not match the archive: listed={sorted(listed)} "
                               f"archived={sorted(names - {MANIFEST_NAME})}")
        existing = [n for n in sorted(names - {MANIFEST_NAME}) + [wal_rel] if (root / n).exists()]
        if existing and not force:
            raise FileExistsError(f"refusing to overwrite {existing} (use --force)")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".state_unpack_", dir=root) as tmp:
            staging = Path(tmp)
            for m in members:
                if m.name != MANIFEST_NAME:
                    tar.extract(m, path=staging, filter="data")
            for rel, meta in manifest["files"].items():
                if _sha256(staging / rel) != meta["sha256"]:
                    raise RuntimeError(f"sha256 mismatch for {rel}: archive is corrupted")
            stale_wal = root / wal_rel
            if stale_wal.exists():
                stale_wal.unlink()
            for rel in manifest["files"]:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging / rel, dest)
    return manifest


def verify(root: Path, baseline: dict[str, object] | None) -> list[str]:
    """Problems found in the current state (empty list = OK)."""
    problems: list[str] = []
    db = root / DB_REL
    wal = db.with_name(db.name + ".wal")
    if not db.is_file():
        return [f"{db} missing"]
    if wal.exists() and wal.stat().st_size > 0:
        problems.append(f"{wal} not merged (writer still open or crashed)")
    try:
        facts = db_facts(db)
    except Exception as exc:  # the database does not even open: never publish it
        return problems + [f"cannot read {db}: {type(exc).__name__}: {exc}"]
    counts: dict[str, int] = facts["table_counts"]  # type: ignore[assignment]
    if not counts.get("bronze.bcb_sgs"):
        problems.append("bronze.bcb_sgs missing or empty")
    if baseline:
        for table, before in baseline.get("table_counts", {}).items():  # type: ignore[union-attr]
            after = counts.get(table)
            if after is None:
                problems.append(f"{table} disappeared (had {before} rows)")
            elif after < before:
                problems.append(f"{table} shrank: {before} -> {after} rows")
        old_gold, new_gold = baseline.get("gold_max_date"), facts["gold_max_date"]
        if old_gold and not new_gold:
            problems.append(f"gold.features_daily vanished or is empty (had max(date) {old_gold})")
        elif old_gold and new_gold and str(new_gold) < str(old_gold):
            problems.append(f"gold.features_daily max(date) went back: {old_gold} -> {new_gold}")
    return problems


def _summary(manifest: dict[str, object]) -> str:
    files = manifest["files"]  # type: ignore[assignment]
    sizes = ", ".join(f"{k}={v['bytes'] / 1e6:.1f} MB" for k, v in files.items())  # type: ignore[union-attr]
    return f"gold_max_date={manifest.get('gold_max_date')} | {sizes}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Pack/unpack/verify the persisted pipeline state.")
    p.add_argument("--root", type=Path, default=ROOT, help="project root (default: this repository)")
    p.add_argument("--log-level", default="INFO")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("pack")
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--checkpoint", action="store_true", help="CHECKPOINT the DuckDB first (exclusive access)")
    sp.add_argument("--manifest-out", type=Path, default=None, help="also write the manifest here")
    su = sub.add_parser("unpack")
    su.add_argument("archive", type=Path)
    su.add_argument("--force", action="store_true", help="overwrite existing state files")
    su.add_argument("--manifest-out", type=Path, default=None, help="write the restored manifest here")
    sv = sub.add_parser("verify")
    sv.add_argument("--baseline", type=Path, default=None, help="manifest of the restored state")
    sub.add_parser("manifest")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = args.root.resolve()

    if args.cmd == "pack":
        manifest = pack(root, args.out, args.checkpoint)
        if args.manifest_out:
            args.manifest_out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"pack ok: {args.out} ({args.out.stat().st_size / 1e6:.1f} MB) | {_summary(manifest)}")
    elif args.cmd == "unpack":
        manifest = unpack(args.archive, root, args.force)
        if args.manifest_out:
            args.manifest_out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"unpack ok: created_at_utc={manifest.get('created_at_utc')} git_sha={manifest.get('git_sha')} "
              f"| {_summary(manifest)}")
    elif args.cmd == "verify":
        baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
        problems = verify(root, baseline)
        if problems:
            for msg in problems:
                print(f"verify FAILED: {msg}")
            return 1
        print("verify ok")
    else:
        print(json.dumps(build_manifest(root), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
