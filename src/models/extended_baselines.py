"""Extended reference baselines on the validation split.

Addresses peer-review baseline breadth without altering the frozen `baselines_val.json`
referenced by `tests/test_paper_numbers.py`:

1. `rolling_zscore` -- unsupervised causal statistical detector using |f_z_24| (no training labels).
2. `random_forest`  -- bagged decision trees with train-fitted median imputation.
3. `hist_gbdt`      -- scikit-learn HistGradientBoostingClassifier (LightGBM-style histogram GBDT
                       with native NaN handling), directly comparable to XGBoost.

All models are evaluated on the exact same 30 validation buildings and 34 causal features.
The held-out test split is never touched here.

Usage:
    python -m src.models.extended_baselines
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.load import (  # noqa: E402
    feature_columns, load_features, load_splits, observed_only, split_frame,
)
from src.evaluation.metrics import event_metrics, point_metrics, select_threshold  # noqa: E402
from src.utils.config import (  # noqa: E402
    GROUP_COL, METRICS_DIR, RANDOM_SEED, TABLES_DIR, TARGET_COL, TIME_COL, environment_info,
)


def _evaluate(name: str, y: np.ndarray, score: np.ndarray, val: pd.DataFrame, fit_s: float) -> dict:
    thr = select_threshold(y, score)
    m = point_metrics(y, score, threshold=thr["threshold"])
    m.update(event_metrics(y, score, val[GROUP_COL].to_numpy(), val[TIME_COL].to_numpy(), thr["threshold"]))
    m["model"] = name
    m["fbeta_optimal"] = thr["fbeta"]
    m["fit_seconds"] = round(fit_s, 1)
    print(
        f"{name:16s} roc_auc={m['roc_auc']:.4f}  pr_auc={m['pr_auc']:.4f}  "
        f"brier={m['brier']:.5f}  recall@fpr1%={m['recall_at_fpr_1pct']:.4f}  "
        f"event_recall={m['event_recall']:.4f}  ({m['fit_seconds']}s)"
    )
    return m


def main() -> int:
    t0 = time.time()
    df = load_features()
    splits = load_splits()
    train = observed_only(split_frame(df, splits, "train"))
    val = observed_only(split_frame(df, splits, "val"))
    feats = feature_columns(df)

    Xtr, ytr = train[feats], train[TARGET_COL].astype(int).to_numpy()
    Xva, yva = val[feats], val[TARGET_COL].astype(int).to_numpy()
    print(f"train {Xtr.shape}  val {Xva.shape}  features {len(feats)}")

    results: dict[str, dict] = {}

    # 1. Unsupervised statistical baseline: |z-score over past 24h| mapped to (0, 1) via tanh(|z|/4)
    t = time.time()
    z24 = np.abs(val["f_z_24"].fillna(0.0).to_numpy(dtype=float))
    z_score = np.tanh(z24 / 4.0)
    results["rolling_zscore"] = _evaluate("rolling_zscore", yva, z_score, val, time.time() - t)

    # 2. Random Forest (bagged trees; subsampled per tree for tractable CPU fit on 1.15M rows)
    t = time.time()
    rf = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            max_depth=14,
            min_samples_leaf=20,
            max_samples=0.25,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )),
    ])
    rf.fit(Xtr, ytr)
    p_rf = rf.predict_proba(Xva)[:, 1]
    results["random_forest"] = _evaluate("random_forest", yva, p_rf, val, time.time() - t)

    # 3. HistGradientBoostingClassifier (LightGBM-style histogram GBDT with native NaN support)
    t = time.time()
    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=8,
        learning_rate=0.05,
        min_samples_leaf=30,
        l2_regularization=5.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=RANDOM_SEED,
    )
    hgb.fit(Xtr, ytr)
    p_hgb = hgb.predict_proba(Xva)[:, 1]
    results["hist_gbdt"] = _evaluate("hist_gbdt", yva, p_hgb, val, time.time() - t)

    # Combine with existing baselines and final XGBoost validation metrics for a complete table
    combined_rows = list(results.values())
    base_path = METRICS_DIR / "baselines_val.json"
    if base_path.exists():
        base = json.loads(base_path.read_text(encoding="utf-8"))["results"]
        for k in ("prior", "logistic", "iforest"):
            if k in base:
                combined_rows.append(base[k])
    xgb_path = METRICS_DIR / "xgb_final_val.json"
    if xgb_path.exists():
        combined_rows.append(json.loads(xgb_path.read_text(encoding="utf-8")))

    payload = {
        "split_evaluated": "val",
        "n_train": int(len(Xtr)),
        "n_val": int(len(Xva)),
        "features": feats,
        "environment": environment_info(),
        "results": results,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = METRICS_DIR / "extended_baselines_val.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    cols = ["model", "roc_auc", "pr_auc", "brier", "recall_at_fpr_1pct", "precision", "recall", "f1", "event_recall"]
    tbl = pd.DataFrame([{c: r.get(c) for c in cols} for r in combined_rows]).sort_values("roc_auc", ascending=False)
    tbl.to_csv(TABLES_DIR / "extended_baselines_val.csv", index=False)

    print(f"\nwrote {out_json} and {TABLES_DIR / 'extended_baselines_val.csv'}  total {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
