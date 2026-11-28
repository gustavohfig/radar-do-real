"""News features for the ablation experiment (not used by default: the labelled history is still too short).

Timing rule (no leakage):
1. Publication time in BRT. Google News items with `published_precision = 'date'` carry a fake 07:00/08:00 UTC
   stamp, so they are treated as published at the END of that local day.
2. Each item goes to the first business day D whose 13:00 BRT cutoff (PTAX anchor) is after the publication.
3. Then an extra lag of `lag_bdays` (default 1) business days: closing headlines ("dólar fecha em alta") describe the
   day itself and would leak the move between the PTAX of D and the close of D, which is part of the target.

Direction sign follows the target: enfraquece_real = +1 (USD up), fortalece_real = -1, neutro = 0. Only labels with
confidence >= `min_confidence` (0.7: below it the eval measured 40% accuracy) count for the direction features.

The production version of this aggregation belongs in dbt (`silver.news_daily`, see dbt/README.md); this module is the
ML-side prototype and the contract the model expects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from enrichment.db import duckdb_connect
from ml.config import DB_PATH, NEWS_FEATURES

DIR_SIGN = {"enfraquece_real": 1.0, "fortalece_real": -1.0, "neutro": 0.0}
CUTOFF_HOUR_BRT = 13


def load_labelled_news(db_path=DB_PATH, prompt_version: str = "classify_v1") -> pd.DataFrame:
    """Labelled news joined with their publication time (short read-only connection)."""
    with duckdb_connect(db_path, read_only=True) as con:
        return con.execute("""
            SELECT n.news_id, n.published_at_utc, n.published_precision, l.relevance, l.direction_brl, l.confidence
            FROM enrichment.news_labels l JOIN bronze.news n USING (news_id)
            WHERE l.prompt_version = ?""", [prompt_version]).df()


def assign_feature_date(news: pd.DataFrame, business_days: pd.Series, lag_bdays: int = 1) -> pd.Series:
    """Business day on which each news item may first be used as a feature (see module docstring)."""
    ts = pd.to_datetime(news["published_at_utc"]).dt.tz_localize("UTC").dt.tz_convert("America/Sao_Paulo")
    ts = ts.dt.tz_localize(None)
    is_date_only = news["published_precision"].eq("date").to_numpy()
    ts = ts.where(~is_date_only, ts.dt.normalize() + pd.Timedelta(hours=23, minutes=59))
    days = pd.DatetimeIndex(sorted(pd.to_datetime(business_days).unique()))
    cutoffs = days + pd.Timedelta(hours=CUTOFF_HOUR_BRT)
    pos = np.searchsorted(cutoffs.values, ts.values, side="right")  # first cutoff strictly after publication
    pos = pos + lag_bdays
    out = pd.Series(pd.NaT, index=news.index, dtype="datetime64[ns]")
    ok = pos < len(days)
    out[ok] = days[pos[ok]]
    return out


def news_daily_features(news: pd.DataFrame, business_days: pd.Series, lag_bdays: int = 1,
                        min_confidence: float = 0.7, min_relevance: float = 0.5) -> pd.DataFrame:
    """One row per feature date with the NEWS_FEATURES columns."""
    df = news.assign(date=assign_feature_date(news, business_days, lag_bdays)).dropna(subset=["date"])
    rel = df.loc[df["relevance"] >= min_relevance]
    conf = rel.loc[rel["confidence"] >= min_confidence].assign(sign=lambda d: d["direction_brl"].astype(object).map(DIR_SIGN).astype(float))
    conf = conf.assign(w=conf["relevance"] * conf["confidence"])
    conf = conf.assign(sw=conf["sign"] * conf["w"], weaken=(conf["sign"] > 0).astype(float))
    g = conf.groupby("date")
    out = pd.DataFrame({
        "news_n_relevant": rel.groupby("date").size().astype(float),
        "news_dir_mean": g["sign"].mean(),
        "news_dir_weighted": g["sw"].sum() / g["w"].sum(),
        "news_share_weaken": g["weaken"].mean(),
    })
    out.index.name = "date"
    return out.reset_index()[["date", *NEWS_FEATURES]]


def attach_news_features(gold: pd.DataFrame, news_daily: pd.DataFrame) -> pd.DataFrame:
    """Left-join news features on `date`.

    Before the first news date everything stays NaN (no history is not "no news"); after it, days without news
    get count 0 and NaN direction (LightGBM handles NaN; the logistic pipeline imputes the training median).
    """
    out = gold.drop(columns=[c for c in NEWS_FEATURES if c in gold.columns]).merge(news_daily, on="date", how="left")
    if len(news_daily):
        covered = out["date"] >= news_daily["date"].min()
        out.loc[covered, "news_n_relevant"] = out.loc[covered, "news_n_relevant"].fillna(0.0)
    return out
