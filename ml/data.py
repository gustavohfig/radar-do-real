"""Read gold.features_daily (short read-only connection) into a local parquet extract, and build ML datasets."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from enrichment.db import duckdb_connect
from ml.config import DB_PATH, EXCLUDE_PATTERNS, ML_DATA_DIR, NEWS_FEATURES, TARGET_PREFIX

logger = logging.getLogger("ml.data")

EXTRACT_NAME = "features_daily.parquet"
META_NAME = "features_daily_meta.json"


def extract_gold(db_path: Path = DB_PATH, out_dir: Path = ML_DATA_DIR) -> Path:
    """Copy gold.features_daily to `out_dir` as parquet (dated copy + latest) and write its metadata."""
    with duckdb_connect(db_path, read_only=True) as con:
        df = con.execute("SELECT * FROM gold.features_daily ORDER BY date").df()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc)
    dated = out_dir / f"features_daily_{stamp:%Y%m%d}.parquet"
    df.to_parquet(dated, index=False)
    latest = out_dir / EXTRACT_NAME
    df.to_parquet(latest, index=False)
    meta = {
        "extracted_at_utc": stamp.isoformat(timespec="seconds"),
        "source": f"{db_path.name}:gold.features_daily",
        "rows": int(len(df)),
        "min_date": str(pd.Timestamp(df["date"].min()).date()),
        "max_date": str(pd.Timestamp(df["date"].max()).date()),
        "sha256": hashlib.sha256(latest.read_bytes()).hexdigest(),
        "dated_file": dated.name,
    }
    (out_dir / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Extracted %d rows of gold.features_daily (%s..%s)", meta["rows"], meta["min_date"], meta["max_date"])
    return latest


def load_extract(out_dir: Path = ML_DATA_DIR, refresh: bool = False, db_path: Path = DB_PATH) -> tuple[pd.DataFrame, dict]:
    """Load the local extract (creating it if missing or if `refresh`) and its metadata."""
    path = out_dir / EXTRACT_NAME
    if refresh or not path.exists():
        extract_gold(db_path, out_dir)
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    for col in ("target_date_1d", "target_date_5d"):
        df[col] = pd.to_datetime(df[col])
    meta_path = out_dir / META_NAME
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return df.sort_values("date").reset_index(drop=True), meta


def discover_features(gold: pd.DataFrame, exclude_extra: tuple[str, ...] = (),
                      include_news: bool = False) -> tuple[str, ...]:
    """Numeric gold columns that are not excluded by EXCLUDE_PATTERNS (+ `exclude_extra`), in gold order.

    News columns are only used when `include_news` (ablation arm).
    """
    patterns = tuple(EXCLUDE_PATTERNS) + tuple(exclude_extra) + (() if include_news else NEWS_FEATURES)
    feats = []
    for col in gold.columns:
        if any(fnmatch.fnmatchcase(col, p) for p in patterns):
            continue
        dt = gold[col].dtype
        if pd.api.types.is_bool_dtype(dt) or not pd.api.types.is_numeric_dtype(dt):
            continue
        feats.append(col)
    check_features(feats, gold.columns)
    if not feats:
        raise ValueError("no features discovered")
    return tuple(feats)


def resolve_features(cfg, gold: pd.DataFrame, include_news: bool = False) -> tuple[str, ...]:
    """cfg.features if pinned, else discovered; `exclude_extra` is applied in both cases."""
    if cfg.features is None:
        return discover_features(gold, cfg.exclude_extra, include_news)
    feats = tuple(f for f in cfg.features if not any(fnmatch.fnmatchcase(f, p) for p in cfg.exclude_extra))
    check_features(feats, gold.columns)
    return feats


def check_features(features: list[str] | tuple[str, ...], columns: pd.Index) -> None:
    """Fail loudly if a target column is used as a feature or a feature is missing."""
    leaked = [f for f in features if f.startswith(TARGET_PREFIX)]
    if leaked:
        raise ValueError(f"target columns cannot be features: {leaked}")
    missing = [f for f in features if f not in columns]
    if missing:
        raise KeyError(f"features not in gold.features_daily: {missing}")


def build_dataset(gold: pd.DataFrame, horizon: int, features: tuple[str, ...], data_start: str,
                  require_target: bool = True) -> pd.DataFrame:
    """Rows with is_complete, date >= data_start and (optionally) a known target, strictly sorted by date.

    Output columns: date, target_date, y (0/1), ret (target log return), ret_1d (next-day return, for the
    strategy P&L) and the features.
    """
    check_features(features, gold.columns)
    df = gold.loc[gold["is_complete"].fillna(False).astype(bool) & (gold["date"] >= pd.Timestamp(data_start))]
    out = pd.DataFrame({
        "date": df["date"],
        "target_date": df[f"target_date_{horizon}d"],
        "y": df[f"target_up_{horizon}d"].astype("Float64").astype(float),
        "ret": df[f"target_ret_{horizon}d"].astype(float),
        "ret_1d": df["target_ret_1d"].astype(float),
    })
    for f in features:
        out[f] = df[f].astype("Float64").astype(float) if df[f].dtype == bool else df[f].astype(float)
    if require_target:
        out = out.loc[out["y"].notna() & out["ret"].notna()]
    out = out.sort_values("date").reset_index(drop=True)
    if not out["date"].is_monotonic_increasing or out["date"].duplicated().any():
        raise ValueError("dates must be strictly increasing")
    # y must be the sign of ret (consistency of the gold contract)
    if require_target and not np.array_equal(out["y"].to_numpy(), (out["ret"] > 0).astype(float).to_numpy()):
        raise ValueError("target_up is not equal to target_ret > 0")
    return out


def class_balance(ds: pd.DataFrame) -> dict:
    """Share of 'up' days overall and per year (documents the class imbalance)."""
    by_year = ds.groupby(ds["date"].dt.year)["y"].mean().round(4)
    return {"n": int(len(ds)), "share_up": round(float(ds["y"].mean()), 4),
            "share_up_by_year": {int(k): float(v) for k, v in by_year.items()}}
