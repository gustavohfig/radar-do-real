"""Upload the FIRST version of the persisted state (GitHub Release `data-latest`) from the local machine.

Run it once, by the repository owner, with no other process holding data/radar.duckdb:

    .venv/Scripts/python.exe scripts/bootstrap_release.py --dry-run   # pack only, print what would be uploaded
    .venv/Scripts/python.exe scripts/bootstrap_release.py             # pack + create the release + upload

What it does:
1. CHECKPOINT the local DuckDB and pack data/radar.duckdb + LLM cache + data/ml/metrics_latest.json
   (scripts/state.py) into a temporary folder.
2. Create the release `data-latest` if it does not exist (pre-release, so it never shows as "Latest").
3. Upload the archive twice (radar_state.tar.gz and radar_state_green.tar.gz) and state_manifest.json, with
   --clobber. Nothing secret goes in the archive (.env is never read or packed).

Needs the GitHub CLI (`gh`) logged in with write access to the repository.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import state  # noqa: E402  (sibling module)

TAG = "data-latest"
LATEST, GREEN = "radar_state.tar.gz", "radar_state_green.tar.gz"
NOTES = ("Estado persistido da rotina diária (GitHub Actions, Fase 9): DuckDB, cache do LLM e métricas do "
         "backtest. Atualizado automaticamente; não é uma versão do código. Ver docs/automation.md.")


def _gh(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=check)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Create the data-latest release with the local state.")
    p.add_argument("--repo", default="gustavohfig/radar-do-real")
    p.add_argument("--root", type=Path, default=state.ROOT)
    p.add_argument("--dry-run", action="store_true", help="pack only; no release is created or changed")
    p.add_argument("--keep", type=Path, default=None, help="copy the archive and manifest to this folder")
    args = p.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / LATEST
        manifest = state.pack(args.root.resolve(), out, do_checkpoint=not args.dry_run)
        mpath = Path(tmp) / state.MANIFEST_NAME
        mpath.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        green = Path(tmp) / GREEN
        shutil.copyfile(out, green)
        print(f"archive: {out.stat().st_size / 1e6:.1f} MB | gold_max_date={manifest['gold_max_date']}")
        for rel, meta in manifest["files"].items():
            print(f"  {rel}: {meta['bytes'] / 1e6:.1f} MB")
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=True)
            for f in (out, mpath):
                shutil.copyfile(f, args.keep / f.name)
            print(f"copies in {args.keep}")
        if args.dry_run:
            print(f"[dry-run] would run: gh release create {TAG} --repo {args.repo} --prerelease (if missing)")
            print(f"[dry-run] would run: gh release upload {TAG} {LATEST} {GREEN} {state.MANIFEST_NAME} --clobber")
            return 0
        if _gh("release", "view", TAG, "--repo", args.repo, check=False).returncode != 0:
            _gh("release", "create", TAG, "--repo", args.repo, "--prerelease", "--latest=false",
                "--title", "Estado da rotina diária", "--notes", NOTES)
            print(f"release {TAG} created")
        _gh("release", "upload", TAG, str(out), str(green), str(mpath), "--repo", args.repo, "--clobber")
        print(f"uploaded {LATEST}, {GREEN} and {state.MANIFEST_NAME} to {args.repo}@{TAG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
