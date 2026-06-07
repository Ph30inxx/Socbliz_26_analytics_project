"""Demand Prediction Agent.

Predicts per-zone, per-hour charger utilization (and expected charging load)
from temporal + spatial + lagged features using gradient boosting. Outputs the
brief's metrics (RMSE, MAE, R2), a congestion probability, and feeds the test
period forecast forward to the Tariff Pricing Agent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config
from .utils import regression_metrics, time_ordered_split, savefig, save_csv, a

# Prefer XGBoost if it installed; otherwise sklearn's HistGradientBoosting
# (always available via system site-packages). Both are strong tabular models.
try:  # pragma: no cover - environment dependent
    from xgboost import XGBRegressor

    def _make_model():
        return XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            random_state=config.RANDOM_STATE)
    MODEL_NAME = "XGBoost"
except Exception:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingRegressor

    def _make_model():
        return HistGradientBoostingRegressor(
            max_iter=400, max_depth=8, learning_rate=0.05,
            random_state=config.RANDOM_STATE)
    MODEL_NAME = "HistGradientBoosting (sklearn)"


FEATURES = [
    "hour", "dow", "is_weekend", "count", "fast_count", "slow_count",
    "area", "fast_ratio", "CBD", "lat", "lon", "price",
    "util_lag1", "util_lag24", "util_roll24", "vol_lag1", "vol_lag24",
]
TARGET = "utilization"


def run_demand_agent(urbanev: pd.DataFrame) -> dict:
    df = urbanev.dropna(subset=["util_lag24", "vol_lag24"]).copy()
    train, test, cutoff = time_ordered_split(df)
    assert train["timestamp"].max() <= test["timestamp"].min(), "leakage!"

    model = _make_model()
    model.fit(train[FEATURES], train[TARGET])
    pred = np.clip(model.predict(test[FEATURES]), 0, 1)

    metrics = regression_metrics(test[TARGET], pred)
    metrics["model"] = MODEL_NAME
    metrics["n_train"] = int(len(train))
    metrics["n_test"] = int(len(test))
    metrics["split_cutoff"] = str(cutoff)
    print(f"  [demand] {MODEL_NAME}: RMSE={metrics['RMSE']:.4f} "
          f"MAE={metrics['MAE']:.4f} R2={metrics['R2']:.3f}")

    # Assemble forecast frame for downstream agents.
    test = test.copy()
    test["pred_utilization"] = pred
    # Congestion probability proxy: logistic transform of margin over the surge
    # line, scaled by the model's residual spread (documented heuristic).
    resid_std = float(np.std(pred - test[TARGET])) or 0.1
    test["congestion_prob"] = 1.0 / (1.0 + np.exp(
        -(test["pred_utilization"] - config.SURGE_UTIL) / resid_std))
    # Expected charging load (kWh) implied by predicted utilization vs realised.
    test["expected_load"] = test["pred_utilization"] * test["count"]

    forecast = test[[
        "timestamp", "zone", "hour", "dow", "is_weekend", "period", "count",
        "area", "CBD", "price", "volume", "utilization", "pred_utilization",
        "congestion_prob", "expected_load", "queue_proxy"]].copy()

    # Persist metrics + a forecast sample.
    save_csv(pd.DataFrame([metrics]), "demand_metrics")
    save_csv(forecast.head(2000), "demand_forecast_sample")

    # Feature importance figure.
    _plot_importance(model, FEATURES)

    # Predicted vs actual intraday calibration.
    cal = forecast.groupby("hour")[["utilization", "pred_utilization"]].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(a(cal.index), a(cal["utilization"]), marker="o", label="Actual", color="#1f6f54")
    ax.plot(a(cal.index), a(cal["pred_utilization"]), marker="s", ls="--",
            label="Predicted", color="#c0392b")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean utilization")
    ax.set_title(f"Demand forecast calibration — {MODEL_NAME} (R²={metrics['R2']:.2f})")
    ax.legend(); ax.set_xticks(range(0, 24, 2))
    savefig(fig, "08_demand_calibration")

    return {"metrics": metrics, "forecast": forecast}


def _plot_importance(model, features) -> None:
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=features).sort_values()
    else:  # HistGradientBoosting has no native importances -> skip gracefully
        return
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(a(imp.index), a(imp.values), color="#1f6f54")
    ax.set_title("Demand Prediction Agent — feature importance")
    ax.set_xlabel("Importance")
    savefig(fig, "09_demand_feature_importance")
    save_csv(imp.sort_values(ascending=False).reset_index()
             .rename(columns={"index": "feature", 0: "importance"}),
             "demand_feature_importance")
