"""Strictly scale-free feature ablation and cross-asset transfer study.

Motivation
----------
SHAP analysis of `xgboost_final` (`results/metrics/shap_summary_final.json`) revealed that
the top-2 features globally are `f_log_value` and `f_abs_diff1`, which retain absolute
magnitude/unit scale (kWh). This experiment drops all 5 scale-dependent features
(`f_log_value`, `f_diff1`, `f_abs_diff1`, `f_delta_24`, `f_delta_168`), leaving 29 strictly
scale-free features, and compares:

1. LEAD1.0-small validation & held-out test performance (including per-building recall spread).
2. SIMULATED geothermal transfer performance both at the frozen building threshold AND with
   unsupervised per-asset quantile calibration (target alert rate 2%, zero fault labels used).

Does NOT overwrite `models/xgb_final.json` or any frozen headline manuscript artifacts.

Usage:
    python -m src.models.scale_free_study
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.load import (  # noqa: E402
    feature_columns, load_features, load_splits, observed_only, split_frame,
)
from src.evaluation.metrics import event_metrics, point_metrics, select_threshold  # noqa: E402
from src.features.build_features import build_feature_frame  # noqa: E402
from src.models.train_xgboost import BASE_PARAMS  # noqa: E402
from src.utils.config import (  # noqa: E402
    GROUP_COL, METRICS_DIR, SYNTHETIC_DIR, TABLES_DIR, TARGET_COL, TIME_COL, VALUE_COL,
    environment_info,
)

SCALE_DEPENDENT_FEATURES = {
    "f_log_value",
    "f_diff1",
    "f_abs_diff1",
    "f_delta_24",
    "f_delta_168",
}


def _score_geothermal(model: xgb.XGBClassifier, feats: list[str], frozen_thr: float, target_alert_rate: float = 0.02) -> dict:
    sig_path = SYNTHETIC_DIR / "geothermal_signals_SIMULATED.csv"
    truth_path = SYNTHETIC_DIR / "geothermal_faults_SIMULATED.json"
    if not sig_path.exists() or not truth_path.exists():
        return {"available": False}

    sig = pd.read_csv(sig_path, parse_dates=[TIME_COL])
    truth = json.loads(truth_path.read_text(encoding="utf-8"))

    rows = []
    for eq, sub in sig.groupby("equipment"):
        d = sub[["timestamp", "value"]].rename(columns={"value": VALUE_COL}).copy()
        d[GROUP_COL] = 0
        d = d.sort_values(TIME_COL)
        ff = build_feature_frame(d)
        X = ff.reindex(columns=feats)
        score = model.predict_proba(X)[:, 1]
        ts = ff[TIME_COL]

        y = np.zeros(len(ts), dtype=int)
        for f in truth["faults"]:
            if f["equipment"] == eq:
                y[(ts >= pd.Timestamp(f["start"])) & (ts <= pd.Timestamp(f["end"]))] = 1

        # Unsupervised per-asset quantile calibration on the first 14 days (336h) of normal operation
        baseline_scores = score[24:336]  # skip initial 24h warmup, strictly before any injected fault
        q_thr = float(np.quantile(baseline_scores, 1.0 - target_alert_rate))

        flag_frozen = score >= frozen_thr
        flag_cal = score >= q_thr
        fault_hours = int(y.sum())
        normal = y == 0
        rows.append({
            "equipment": eq,
            "roc_auc": round(float(roc_auc_score(y, score)), 4),
            "pr_auc": round(float(average_precision_score(y, score)), 4),
            "fault_hours": fault_hours,
            "flagged_frozen_thr": int((flag_frozen & (y == 1)).sum()),
            "calibrated_thr": round(q_thr, 6),
            "flagged_calibrated_thr": int((flag_cal & (y == 1)).sum()),
            "recall_calibrated_thr": round(float((flag_cal & (y == 1)).sum() / max(fault_hours, 1)), 4),
            "fpr_calibrated_thr": round(float((flag_cal & normal).sum() / max(int(normal.sum()), 1)), 4),
            "simulated": True,
        })

    t = pd.DataFrame(rows)
    return {
        "available": True,
        "simulated": True,
        "target_alert_rate": target_alert_rate,
        "mean_roc_auc": round(float(t["roc_auc"].mean()), 4),
        "mean_pr_auc": round(float(t["pr_auc"].mean()), 4),
        "fault_hours": int(t["fault_hours"].sum()),
        "fault_hours_flagged_frozen": int(t["flagged_frozen_thr"].sum()),
        "fault_hours_flagged_calibrated": int(t["flagged_calibrated_thr"].sum()),
        "per_equipment": rows,
    }


def main() -> int:
    t0 = time.time()
    df = load_features()
    splits = load_splits()
    train = observed_only(split_frame(df, splits, "train"))
    val = observed_only(split_frame(df, splits, "val"))
    test = observed_only(split_frame(df, splits, "test"))

    all_feats = feature_columns(df)
    sf_feats = [f for f in all_feats if f not in SCALE_DEPENDENT_FEATURES]

    params = dict(BASE_PARAMS)
    tuning_path = METRICS_DIR / "tuning_best.json"
    if tuning_path.exists():
        tuned = json.loads(tuning_path.read_text(encoding="utf-8"))["best_params"]
        allowed = {"max_depth", "learning_rate", "min_child_weight", "subsample",
                   "colsample_bytree", "reg_lambda", "reg_alpha", "gamma"}
        params.update({k: v for k, v in tuned.items() if k in allowed})

    Xtr, ytr = train[sf_feats], train[TARGET_COL].astype(int).to_numpy()
    Xva, yva = val[sf_feats], val[TARGET_COL].astype(int).to_numpy()
    Xte, yte = test[sf_feats], test[TARGET_COL].astype(int).to_numpy()

    print(f"scale-free features: {len(sf_feats)} (dropped {sorted(SCALE_DEPENDENT_FEATURES)})")
    model = xgb.XGBClassifier(**params)
    t_fit = time.time()
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    fit_s = time.time() - t_fit

    p_va = model.predict_proba(Xva)[:, 1]
    thr = select_threshold(yva, p_va)
    val_m = point_metrics(yva, p_va, threshold=thr["threshold"])
    val_m.update(event_metrics(yva, p_va, val[GROUP_COL].to_numpy(), val[TIME_COL].to_numpy(), thr["threshold"]))

    p_te = model.predict_proba(Xte)[:, 1]
    test_m = point_metrics(yte, p_te, threshold=thr["threshold"])
    test_m.update(event_metrics(yte, p_te, test[GROUP_COL].to_numpy(), test[TIME_COL].to_numpy(), thr["threshold"]))

    pred_df = test[[GROUP_COL, TARGET_COL]].copy()
    pred_df["pred"] = (p_te >= thr["threshold"]).astype(int)
    per_b = pred_df.groupby(GROUP_COL).apply(
        lambda g: float(((g["pred"] == 1) & (g[TARGET_COL] == 1)).sum() / max(int(g[TARGET_COL].sum()), 1)),
        include_groups=False,
    )
    test_m["per_building_recall_median"] = float(per_b.median())
    test_m["per_building_recall_min"] = float(per_b.min())
    test_m["per_building_recall_below_0p5"] = int((per_b < 0.5).sum())

    geo_sf = _score_geothermal(model, sf_feats, thr["threshold"])

    # Also evaluate unsupervised per-asset calibration on the frozen full model for direct comparison
    from src.inference.service import AnomalyScorer
    full_scorer = AnomalyScorer("final")
    geo_full_cal = _score_geothermal(full_scorer.model, full_scorer.feature_order, full_scorer.threshold)

    full_test = json.loads((METRICS_DIR / "holdout_test_final.json").read_text(encoding="utf-8"))

    payload = {
        "dropped_features": sorted(SCALE_DEPENDENT_FEATURES),
        "n_features": len(sf_feats),
        "features": sf_feats,
        "fit_seconds": round(fit_s, 1),
        "best_iteration": int(getattr(model, "best_iteration", 0) or 0),
        "val_metrics": val_m,
        "test_metrics": test_m,
        "full_model_test_reference": {
            "n_features": len(all_feats),
            "roc_auc": full_test["roc_auc"],
            "pr_auc": full_test["pr_auc"],
            "brier": full_test["brier"],
            "event_recall": full_test["event_recall"],
        },
        "geothermal_transfer_SIMULATED": {
            "scale_free_model": geo_sf,
            "full_model_with_per_asset_calibration": geo_full_cal,
        },
        "environment": environment_info(),
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = METRICS_DIR / "scale_free_ablation.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    comp = pd.DataFrame([
        {
            "variant": "xgboost_final (34 feat)",
            "test_roc_auc": full_test["roc_auc"],
            "test_pr_auc": full_test["pr_auc"],
            "test_brier": full_test["brier"],
            "test_event_recall": full_test["event_recall"],
            "geo_mean_roc_auc_SIM": geo_full_cal.get("mean_roc_auc"),
            "geo_faults_frozen_SIM": geo_full_cal.get("fault_hours_flagged_frozen"),
            "geo_faults_calibrated_SIM": geo_full_cal.get("fault_hours_flagged_calibrated"),
        },
        {
            "variant": "xgboost_scale_free (29 feat)",
            "test_roc_auc": test_m["roc_auc"],
            "test_pr_auc": test_m["pr_auc"],
            "test_brier": test_m["brier"],
            "test_event_recall": test_m["event_recall"],
            "geo_mean_roc_auc_SIM": geo_sf.get("mean_roc_auc"),
            "geo_faults_frozen_SIM": geo_sf.get("fault_hours_flagged_frozen"),
            "geo_faults_calibrated_SIM": geo_sf.get("fault_hours_flagged_calibrated"),
        },
    ])
    comp.to_csv(TABLES_DIR / "scale_free_comparison.csv", index=False)

    print(comp.to_string(index=False))
    print(f"\nwrote {out_json}  total {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
