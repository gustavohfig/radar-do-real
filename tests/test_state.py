"""Unit tests (no network) for scripts/state.py: pack/unpack/verify of the persisted pipeline state."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("radar_state", PROJECT_ROOT / "scripts" / "state.py")
state = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(state)


def _make_root(root: Path, *, bcb_rows: int = 3, gold_dates: tuple[str, ...] = ("2026-11-25", "2026-11-26"),
               with_optional: bool = True) -> Path:
    """Minimal project root with a DuckDB holding the schemas the manifest looks at."""
    db = root / state.DB_REL
    db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db))
    try:
        for schema in ("bronze", "enrichment", "forecast", "gold", "silver"):
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        con.execute("CREATE TABLE bronze.bcb_sgs (series_id INT, date DATE, value DOUBLE)")
        for i in range(bcb_rows):
            con.execute("INSERT INTO bronze.bcb_sgs VALUES (1, DATE '2026-11-01' + ?::INT, 5.0)", [i])
        con.execute("CREATE TABLE bronze.fred_first_seen (series_id TEXT, obs_date DATE)")
        con.execute("INSERT INTO bronze.fred_first_seen VALUES ('DFF', DATE '2026-11-26')")
        con.execute("CREATE TABLE enrichment.news_labels (news_id TEXT)")
        con.execute("INSERT INTO enrichment.news_labels VALUES ('a'), ('b')")
        con.execute("CREATE TABLE forecast.predictions (date DATE, h INT)")
        con.execute("INSERT INTO forecast.predictions VALUES (DATE '2026-11-26', 1)")
        con.execute("CREATE TABLE silver.tmp (x INT)")  # not append-only: never compared
        con.execute("CREATE TABLE gold.features_daily (date DATE)")
        for d in gold_dates:
            con.execute("INSERT INTO gold.features_daily VALUES (CAST(? AS DATE))", [d])
        con.execute("CHECKPOINT")
    finally:
        con.close()
    if with_optional:
        cache = root / state.OPTIONAL[0]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(b"sqlite-ish bytes")
        metrics = root / state.OPTIONAL[1]
        metrics.parent.mkdir(parents=True, exist_ok=True)
        metrics.write_text('{"auc": 0.52}', encoding="utf-8")
    return root


def _tar_with(path: Path, entries: dict[str, bytes], *, manifest: dict | None = None,
              symlink: tuple[str, str] | None = None) -> Path:
    """Hand-made tar.gz (for malicious / corrupted archives)."""
    with tarfile.open(path, "w:gz") as tar:
        if manifest is not None:
            entries = {state.MANIFEST_NAME: json.dumps(manifest).encode(), **entries}
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink[0])
            info.type = tarfile.SYMTYPE
            info.linkname = symlink[1]
            tar.addfile(info)
    return path


@pytest.fixture()
def src(tmp_path: Path) -> Path:
    return _make_root(tmp_path / "src")


@pytest.fixture()
def packed(src: Path, tmp_path: Path) -> tuple[Path, dict]:
    out = tmp_path / "out" / "radar_state.tar.gz"
    manifest = state.pack(src, out, do_checkpoint=True)
    return out, manifest


# --- pack / unpack -------------------------------------------------------------------------------------------

def test_pack_contents_are_the_fixed_list(packed: tuple[Path, dict]) -> None:
    out, manifest = packed
    with tarfile.open(out, "r:gz") as tar:
        names = sorted(tar.getnames())
    assert names == sorted([state.MANIFEST_NAME, state.DB_REL, *state.OPTIONAL])
    assert not out.with_name(out.name + ".partial").exists()
    assert manifest["table_counts"] == {"bronze.bcb_sgs": 3, "bronze.fred_first_seen": 1,
                                        "enrichment.news_labels": 2, "forecast.predictions": 1}
    assert manifest["gold_max_date"] == "2026-11-26"


def test_pack_without_optional_files(tmp_path: Path) -> None:
    root = _make_root(tmp_path / "r", with_optional=False)
    manifest = state.pack(root, tmp_path / "s.tar.gz", do_checkpoint=False)
    assert list(manifest["files"]) == [state.DB_REL]


def test_pack_refuses_pending_wal_without_checkpoint(src: Path, tmp_path: Path) -> None:
    (src / (state.DB_REL + ".wal")).write_bytes(b"x")
    with pytest.raises(RuntimeError, match="checkpoint"):
        state.pack(src, tmp_path / "s.tar.gz", do_checkpoint=False)


def test_pack_requires_database(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(Exception):
        state.pack(tmp_path / "empty", tmp_path / "s.tar.gz", do_checkpoint=False)


def test_roundtrip_pack_unpack(src: Path, packed: tuple[Path, dict], tmp_path: Path) -> None:
    out, manifest = packed
    dst = tmp_path / "dst"
    restored = state.unpack(out, dst, force=False)
    assert restored == json.loads(json.dumps(manifest))
    for rel in manifest["files"]:
        assert (dst / rel).read_bytes() == (src / rel).read_bytes()
    assert not (dst / state.MANIFEST_NAME).exists()  # the manifest is returned, not extracted
    assert state.verify(dst, restored) == []


def test_unpack_refuses_to_overwrite_without_force(packed: tuple[Path, dict], tmp_path: Path) -> None:
    out, _ = packed
    dst = tmp_path / "dst"
    (dst / "data").mkdir(parents=True)
    (dst / state.DB_REL).write_bytes(b"local db, keep me")
    with pytest.raises(FileExistsError):
        state.unpack(out, dst, force=False)
    assert (dst / state.DB_REL).read_bytes() == b"local db, keep me"
    state.unpack(out, dst, force=True)
    assert (dst / state.DB_REL).read_bytes() != b"local db, keep me"


@pytest.mark.parametrize("evil", ["../evil.txt", "data/../../evil.txt", "/tmp/evil_abs.txt", "./data/radar.duckdb",
                                  "data/bronze/x.json", ".env"])
def test_unpack_rejects_unexpected_names(evil: str, tmp_path: Path) -> None:
    arc = _tar_with(tmp_path / "evil.tar.gz", {state.DB_REL: b"db", evil: b"pwned"},
                    manifest={"files": {}})
    dst = tmp_path / "deep" / "dst"
    with pytest.raises(RuntimeError, match="unexpected"):
        state.unpack(arc, dst, force=True)
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "deep" / "evil.txt").exists()
    assert not (dst / state.DB_REL).exists()  # nothing extracted at all


def test_unpack_rejects_symlink_member(tmp_path: Path) -> None:
    arc = _tar_with(tmp_path / "link.tar.gz", {}, manifest={"files": {}},
                    symlink=(state.DB_REL, "../../outside.duckdb"))
    with pytest.raises(RuntimeError, match="non-regular"):
        state.unpack(arc, tmp_path / "dst", force=True)


def test_unpack_requires_manifest_and_db(tmp_path: Path) -> None:
    no_manifest = _tar_with(tmp_path / "a.tar.gz", {state.DB_REL: b"db"})
    with pytest.raises(RuntimeError, match="no"):
        state.unpack(no_manifest, tmp_path / "d1", force=True)
    no_db = _tar_with(tmp_path / "b.tar.gz", {}, manifest={"files": {}})
    with pytest.raises(RuntimeError, match="no"):
        state.unpack(no_db, tmp_path / "d2", force=True)


def test_unpack_rejects_sha_mismatch(tmp_path: Path) -> None:
    payload = b"real database bytes"
    bad = {"files": {state.DB_REL: {"bytes": len(payload), "sha256": hashlib.sha256(b"other").hexdigest()}}}
    arc = _tar_with(tmp_path / "bad.tar.gz", {state.DB_REL: payload}, manifest=bad)
    with pytest.raises(RuntimeError, match="sha256"):
        state.unpack(arc, tmp_path / "dst", force=False)


def test_unpack_detects_truncated_archive(packed: tuple[Path, dict], tmp_path: Path) -> None:
    out, _ = packed
    cut = tmp_path / "cut.tar.gz"
    data = out.read_bytes()
    cut.write_bytes(data[: len(data) // 2])
    with pytest.raises((tarfile.TarError, EOFError, OSError)):
        state.unpack(cut, tmp_path / "dst", force=False)


def test_unpack_requires_manifest_to_cover_every_extracted_file(tmp_path: Path) -> None:
    arc = _tar_with(tmp_path / "m.tar.gz", {state.DB_REL: b"unchecked"}, manifest={"files": {}})
    with pytest.raises(RuntimeError):
        state.unpack(arc, tmp_path / "dst", force=False)


def test_unpack_stale_wal_is_a_conflict_and_force_deletes_it(packed: tuple[Path, dict], tmp_path: Path) -> None:
    out, _ = packed
    dst = tmp_path / "dst"
    (dst / "data").mkdir(parents=True)
    wal = dst / (state.DB_REL + ".wal")
    wal.write_bytes(b"stale wal of another database")
    with pytest.raises(FileExistsError, match="wal"):
        state.unpack(out, dst, force=False)
    assert wal.exists() and not (dst / state.DB_REL).exists()
    state.unpack(out, dst, force=True)
    assert not wal.exists()
    assert state.verify(dst, None) == []


def test_unpack_sha_mismatch_leaves_root_untouched(tmp_path: Path) -> None:
    payload = b"corrupted database bytes"
    bad = {"files": {state.DB_REL: {"bytes": len(payload), "sha256": "0" * 64}}}
    arc = _tar_with(tmp_path / "bad.tar.gz", {state.DB_REL: payload}, manifest=bad)
    dst = tmp_path / "dst"
    (dst / "data").mkdir(parents=True)
    (dst / state.DB_REL).write_bytes(b"local db, keep me")
    with pytest.raises(RuntimeError, match="sha256"):
        state.unpack(arc, dst, force=True)
    assert (dst / state.DB_REL).read_bytes() == b"local db, keep me"  # staged, never moved into place
    assert not list(dst.glob(".state_unpack_*"))  # staging folder cleaned up


def test_unpack_rejects_manifest_listing_missing_file(tmp_path: Path) -> None:
    payload = b"db"
    sha = hashlib.sha256(payload).hexdigest()
    manifest = {"files": {state.DB_REL: {"bytes": 2, "sha256": sha},
                          state.OPTIONAL[1]: {"bytes": 1, "sha256": sha}}}
    arc = _tar_with(tmp_path / "m.tar.gz", {state.DB_REL: payload}, manifest=manifest)
    with pytest.raises(RuntimeError, match="manifest does not match"):
        state.unpack(arc, tmp_path / "dst", force=False)


def test_unpack_leaves_no_staging_folder(packed: tuple[Path, dict], tmp_path: Path) -> None:
    out, _ = packed
    dst = tmp_path / "dst"
    state.unpack(out, dst, force=False)
    assert sorted(p.name for p in dst.iterdir()) == ["data"]


# --- verify --------------------------------------------------------------------------------------------------

def _baseline(root: Path) -> dict:
    return state.build_manifest(root)


def test_verify_accepts_good_state_and_growth(src: Path) -> None:
    base = _baseline(src)
    con = duckdb.connect(str(src / state.DB_REL))
    con.execute("INSERT INTO bronze.fred_first_seen VALUES ('DGS2', DATE '2026-11-27')")
    con.execute("INSERT INTO gold.features_daily VALUES (DATE '2026-11-27')")
    con.execute("CREATE TABLE bronze.brand_new (x INT)")  # a new table is fine
    con.close()
    assert state.verify(src, base) == []
    assert state.verify(src, None) == []


def test_verify_rejects_table_losing_rows(src: Path) -> None:
    base = _baseline(src)
    con = duckdb.connect(str(src / state.DB_REL))
    con.execute("DELETE FROM bronze.fred_first_seen")
    con.close()
    problems = state.verify(src, base)
    assert any("bronze.fred_first_seen shrank: 1 -> 0" in p for p in problems)


def test_verify_rejects_table_disappearing(src: Path) -> None:
    base = _baseline(src)
    con = duckdb.connect(str(src / state.DB_REL))
    con.execute("DROP TABLE forecast.predictions")
    con.close()
    assert any("forecast.predictions disappeared" in p for p in state.verify(src, base))


def test_verify_ignores_silver_shrinking(src: Path) -> None:
    base = _baseline(src)
    con = duckdb.connect(str(src / state.DB_REL))
    con.execute("DROP TABLE silver.tmp")
    con.close()
    assert state.verify(src, base) == []


def test_verify_rejects_pending_wal(src: Path) -> None:
    (src / (state.DB_REL + ".wal")).write_bytes(b"x")
    assert any("not merged" in p for p in state.verify(src, None))


def test_verify_rejects_gold_going_back(src: Path) -> None:
    base = _baseline(src)
    con = duckdb.connect(str(src / state.DB_REL))
    con.execute("DELETE FROM gold.features_daily WHERE date = DATE '2026-11-26'")
    con.close()
    assert any("went back: 2026-11-26 -> 2026-11-25" in p for p in state.verify(src, base))


def test_verify_rejects_gold_vanishing(src: Path) -> None:
    base = _baseline(src)
    con = duckdb.connect(str(src / state.DB_REL))
    con.execute("DELETE FROM gold.features_daily")
    con.close()
    assert state.verify(src, base) != []


def test_verify_rejects_empty_ptax_and_missing_or_corrupt_db(tmp_path: Path) -> None:
    empty = _make_root(tmp_path / "empty", bcb_rows=0)
    assert any("bcb_sgs missing or empty" in p for p in state.verify(empty, None))
    (tmp_path / "none").mkdir()
    assert any("missing" in p for p in state.verify(tmp_path / "none", None))
    corrupt = tmp_path / "corrupt"
    (corrupt / "data").mkdir(parents=True)
    (corrupt / state.DB_REL).write_bytes(b"this is not a duckdb file" * 100)
    assert any("cannot read" in p for p in state.verify(corrupt, None))


def test_cli_verify_exit_codes(src: Path, tmp_path: Path) -> None:
    base_path = tmp_path / "restored_manifest.json"
    base_path.write_text(json.dumps(_baseline(src)), encoding="utf-8")
    assert state.main(["--root", str(src), "verify", "--baseline", str(base_path)]) == 0
    con = duckdb.connect(str(src / state.DB_REL))
    con.execute("DELETE FROM enrichment.news_labels WHERE news_id = 'a'")
    con.close()
    assert state.main(["--root", str(src), "verify", "--baseline", str(base_path)]) == 1


def test_cli_pack_then_unpack(src: Path, tmp_path: Path) -> None:
    out, mout = tmp_path / "o" / "s.tar.gz", tmp_path / "o" / "m.json"
    assert state.main(["--root", str(src), "pack", "--checkpoint", "--out", str(out), "--manifest-out", str(mout)]) == 0
    rout = tmp_path / "restored.json"
    dst = tmp_path / "dst"
    dst.mkdir()
    assert state.main(["--root", str(dst), "unpack", str(out), "--manifest-out", str(rout)]) == 0
    assert json.loads(rout.read_text(encoding="utf-8"))["files"] == json.loads(mout.read_text(encoding="utf-8"))["files"]
