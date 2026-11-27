"""Repeated outer 5-fold building-disjoint cross-validation across all 200 buildings.

Addresses single-split variance and validation-reuse concerns:
- All 200 buildings are partitioned into 5 disjoint outer test folds (40 unseen buildings each),
  balanced by per-building anomaly rate.
- Inside each fold, the remaining 160 buildings are split building-disjoint into 130 train +
  30 internal validation buildings used strictly for early stopping and F2 threshold selection.
- Every outer test fold is scored once with its fold-internal threshold, yielding an honest
  mean +/- std distribution across all 200 buildings.

Usage:
    python -m src.evaluation.multisplit
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.load import feature_columns, load_features, observed_only  # noqa: E402
from src.evaluation.metrics import event_metrics, point_metrics, select_threshold  # noqa: E402
from src.models.train_xgboost import BASE_PARAMS  # noqa: E402
from src.utils.config import (  # noqa: E402
    GROUP_COL, METRICS_DIR, RANDOM_SEED, TABLES_DIR, TARGET_COL, TIME_COL, environment_info,
)


def make_outer_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = RANDOM_SEED) -> list[list[int]]:
    """Partition all unique buildings into `n_folds` disjoint folds balanced by anomaly rate."""
    g = df.groupby(GROUP_COL)[TARGET_COL].mean()
    buildings = g.index.to_numpy()
    rng = np.random.default_rng(seed)
    jitter = rng.permutation(len(buildings))
    order = buildings[np.lexsort((jitter, g.to_numpy()))]
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for i, b in enumerate(order):
        folds[i % n_folds].append(int(b))
    return [sorted(f) for f in folds]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-rounds", type=int, default=500)
    args = ap.parse_args()

    t0 = time.time()
    df = observed_only(load_features())
    feats = feature_columns(df)
    outer_folds = make_outer_folds(df, n_folds=args.folds, seed=RANDOM_SEED)

    params = dict(BASE_PARAMS)
    tuning_path = METRICS_DIR / "tuning_best.json"
    if tuning_path.exists():
        tuned = json.loads(tuning_path.read_text(encoding="utf-8"))["best_params"]
        allowed = {"max_depth", "learning_rate", "min_child_weight", "subsample",
                   "colsample_bytree", "reg_lambda", "reg_alpha", "gamma"}
        params.update({k: v for k, v in tuned.items() if k in allowed})
    params["n_estimators"] = args.max_rounds
    params["early_stopping_rounds"] = 40

    fold_rows = []
    for k, test_ids in enumerate(outer_folds):
        t_fold = time.time()
        rem_ids = [b for j, f in enumerate(outer_folds) if j != k for b in f]
        # Deterministic internal building-disjoint validation (30 buildings) inside remaining 160
        rem_df = df[df[GROUP_COL].isin(rem_ids)]
        rem_rates = rem_df.groupby(GROUP_COL)[TARGET_COL].mean().sort_values()
        rem_sorted = rem_rates.index.to_list()
        val_idx = set(np.linspace(0, len(rem_sorted) - 1, 30).round().astype(int))
        val_ids = [int(rem_sorted[i]) for i in range(len(rem_sorted)) if i in val_idx]
        tr_ids = [int(rem_sorted[i]) for i in range(len(rem_sorted)) if i not in val_idx]

        assert not (set(tr_ids) & set(val_ids))
        assert not (set(tr_ids) & set(test_ids))
        assert not (set(val_ids) & set(test_ids))

        tr = df[df[GROUP_COL].isin(tr_ids)]
        va = df[df[GROUP_COL].isin(val_ids)]
        te = df[df[GROUP_COL].isin(test_ids)]

        model = xgb.XGBClassifier(**params)
        model.fit(tr[feats], tr[TARGET_COL].astype(int).to_numpy(),
                  eval_set=[(va[feats], va[TARGET_COL].astype(int).to_numpy())], verbose=False)

        p_va = model.predict_proba(va[feats])[:, 1]
        thr = select_threshold(va[TARGET_COL].astype(int).to_numpy(), p_va)["threshold"]

        p_te = model.predict_proba(te[feats])[:, 1]
        y_te = te[TARGET_COL].astype(int).to_numpy()
        m = point_metrics(y_te, p_te, threshold=thr)
        m.update(event_metrics(y_te, p_te, te[GROUP_COL].to_numpy(), te[TIME_COL].to_numpy(), thr))

        pred_df = te[[GROUP_COL, TARGET_COL]].copy()
        pred_df["pred"] = (p_te >= thr).astype(int)
        per_b = pred_df.groupby(GROUP_COL).apply(
            lambda g: float(((g["pred"] == 1) & (g[TARGET_COL] == 1)).sum() / max(int(g[TARGET_COL].sum()), 1)),
            include_groups=False,
        )

        row = {
            "fold": k + 1,
            "n_test_buildings": len(test_ids),
            "n_test_rows": int(len(te)),
            "threshold": round(float(thr), 6),
            "roc_auc": round(float(m["roc_auc"]), 5),
            "pr_auc": round(float(m["pr_auc"]), 5),
            "brier": round(float(m["brier"]), 6),
            "recall_at_fpr_1pct": round(float(m["recall_at_fpr_1pct"]), 5),
            "event_recall": round(float(m["event_recall"]), 5),
            "median_building_recall": round(float(per_b.median()), 5),
            "min_building_recall": round(float(per_b.min()), 5),
            "fit_seconds": round(time.time() - t_fold, 1),
        }
        fold_rows.append(row)
        print(
            f"fold {k+1}/{args.folds}  roc_auc={row['roc_auc']:.4f}  pr_auc={row['pr_auc']:.4f}  "
            f"brier={row['brier']:.5f}  event_recall={row['event_recall']:.4f}  "
            f"med_b_rec={row['median_building_recall']:.3f}  ({row['fit_seconds']}s)"
        )

    tbl = pd.DataFrame(fold_rows)
    summary = {}
    for col in ("roc_auc", "pr_auc", "brier", "recall_at_fpr_1pct", "event_recall", "median_building_recall"):
        summary[col] = {
            "mean": round(float(tbl[col].mean()), 5),
            "std": round(float(tbl[col].std(ddof=1)), 5),
            "min": round(float(tbl[col].min()), 5),
            "max": round(float(tbl[col].max()), 5),
        }

    payload = {
        "protocol": f"{args.folds}-fold outer building-disjoint CV (40 unseen buildings/fold; internal 130/30 train/val)",
        "n_folds": args.folds,
        "max_rounds": args.max_rounds,
        "summary": summary,
        "folds": fold_rows,
        "environment": environment_info(),
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = METRICS_DIR / "multisplit_cv.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tbl.to_csv(TABLES_DIR / "multisplit_cv.csv", index=False)

    print("\n5-fold outer summary (mean +/- std):")
    for col, s in summary.items():
        print(f"  {col:24s}: {s['mean']:.4f} +/- {s['std']:.4f}  [{s['min']:.4f}, {s['max']:.4f}]")
    print(f"\nwrote {out_json}  total {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
