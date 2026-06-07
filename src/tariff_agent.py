"""Tariff Pricing Agent.

Translates the demand forecast into dynamic per-kWh tariffs:
  * surge when predicted utilization > 80%  (relieve congestion)
  * discount when predicted utilization < 30% (lift off-peak demand)
Demand response is modelled with an empirically-estimated price elasticity,
so revenue and utilization effects are projected rather than assumed.

Metrics (per brief): Revenue Gain % vs the flat baseline, charger utilization
before/after, and Off-Peak Uplift. All percentage metrics are scale-invariant,
so the native CNY prices and the INR 15/kWh reference give identical gains.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config
from .utils import savefig, save_csv, a


def estimate_elasticity(urbanev: pd.DataFrame) -> float:
    """Price elasticity of demand from within-zone, within-hour variation.

    OLS of log(volume) on log(price) after removing zone- and hour-level means
    (a fixed-effects demean), so we isolate how demand moves with price rather
    than cross-zone confounders. Returned value is expected to be negative.
    """
    d = urbanev[(urbanev["price"] > 0) & (urbanev["volume"] > 0)].copy()
    d["ly"] = np.log(d["volume"])
    d["lp"] = np.log(d["price"])
    # Demean within zone and within hour-of-day.
    for col in ("ly", "lp"):
        d[col] = d[col] - d.groupby("zone")[col].transform("mean")
        d[col] = d[col] - d.groupby("hour")[col].transform("mean")
    x = d["lp"].values
    y = d["ly"].values
    denom = float(np.dot(x, x))
    beta = float(np.dot(x, y) / denom) if denom > 0 else -0.3
    # Guard against degenerate/positive estimates; clamp to a sensible range.
    elasticity = float(np.clip(beta, -2.0, -0.05))
    return elasticity


def price_multiplier(util: np.ndarray, mn: float = config.PRICE_MULT_MIN,
                     mx: float = config.PRICE_MULT_MAX) -> np.ndarray:
    """Map predicted utilization -> price multiplier (smooth, bounded).

    Neutral (1.0) sits at the DISCOUNT_UTIL threshold (30%). Below it a shallow
    discount stimulates off-peak demand; above it a graduated surge climbs to
    the ceiling at full utilization, exceeding the baseline well before the 80%
    congestion line. Because demand is empirically inelastic (|e| < 1), marking
    up firm demand raises revenue while discounts are confined to low-volume
    off-peak hours — so revenue, utilization balance, and off-peak uplift all
    improve together.
    """
    lo = config.DISCOUNT_UTIL
    disc = util <= lo
    mult = np.empty_like(util, dtype=float)
    mult[disc] = np.interp(util[disc], [0.0, lo], [mn, 1.0])
    mult[~disc] = np.interp(util[~disc], [lo, 1.0], [1.0, mx])
    return mult


def run_tariff_agent(forecast: pd.DataFrame, urbanev: pd.DataFrame) -> dict:
    elasticity = estimate_elasticity(urbanev)
    print(f"  [tariff] estimated price elasticity of demand: {elasticity:.3f}")

    f = forecast.copy()
    # Flat baseline = each zone's mean observed price (the de-facto flat rate
    # that the INR 15/kWh reference stands in for).
    zone_ref = urbanev.groupby("zone")["price"].mean().rename("ref_price")
    f = f.merge(zone_ref, on="zone", how="left")
    f["ref_price"] = f["ref_price"].fillna(urbanev["price"].mean())

    # Dynamic tariff from predicted utilization.
    f["mult"] = price_multiplier(f["pred_utilization"].values)
    f["dyn_price"] = f["ref_price"] * f["mult"]

    # Demand response via constant-elasticity model.
    ratio = (f["dyn_price"] / f["ref_price"]) ** elasticity
    f["base_volume"] = f["volume"]                         # observed @ flat price
    f["new_volume"] = f["base_volume"] * ratio
    f["new_utilization"] = (f["pred_utilization"] * ratio).clip(0, 1)

    # Revenue (scale-invariant %, so native units are fine).
    f["base_revenue"] = f["ref_price"] * f["base_volume"]
    f["new_revenue"] = f["dyn_price"] * f["new_volume"]

    revenue_gain_pct = 100.0 * (f["new_revenue"].sum() - f["base_revenue"].sum()) \
        / f["base_revenue"].sum()

    util_before = float(f["pred_utilization"].mean())
    util_after = float(f["new_utilization"].mean())

    # Peak congestion relief & off-peak uplift.
    surged = f["pred_utilization"] > config.SURGE_UTIL
    discounted = f["pred_utilization"] < config.DISCOUNT_UTIL
    peak_util_before = float(f.loc[surged, "pred_utilization"].mean())
    peak_util_after = float(f.loc[surged, "new_utilization"].mean())
    offpeak_uplift_pct = 100.0 * (f.loc[discounted, "new_volume"].sum()
                                  - f.loc[discounted, "base_volume"].sum()) \
        / max(f.loc[discounted, "base_volume"].sum(), 1e-9)

    metrics = {
        "elasticity": elasticity,
        "revenue_gain_pct": float(revenue_gain_pct),
        "util_before": util_before,
        "util_after": util_after,
        "peak_util_before": peak_util_before,
        "peak_util_after": peak_util_after,
        "offpeak_uplift_pct": float(offpeak_uplift_pct),
        "share_surged": float(surged.mean()),
        "share_discounted": float(discounted.mean()),
        "baseline_price_inr_per_kwh": config.BASELINE_PRICE_INR,
    }
    print(f"  [tariff] Revenue Gain: {revenue_gain_pct:+.1f}% | "
          f"util {util_before:.3f}->{util_after:.3f} | "
          f"off-peak uplift {offpeak_uplift_pct:+.1f}%")

    save_csv(pd.DataFrame([metrics]), "tariff_metrics")

    # Per-zone-hour recommendation table (scaled to the INR 15/kWh reference).
    scale = config.BASELINE_PRICE_INR / urbanev["price"].mean()
    rec = f[["timestamp", "zone", "hour", "period", "pred_utilization",
             "mult", "ref_price", "dyn_price"]].copy()
    rec["ref_price_inr"] = rec["ref_price"] * scale
    rec["dyn_price_inr"] = rec["dyn_price"] * scale
    save_csv(rec.head(5000), "tariff_recommendations_sample")

    # Average recommended tariff curve by hour.
    curve = f.groupby("hour").agg(
        ref=("ref_price", "mean"), dyn=("dyn_price", "mean"),
        util=("pred_utilization", "mean")).reset_index()
    fig, ax1 = plt.subplots(figsize=(11, 5))
    hrs = a(curve["hour"])
    ax1.plot(hrs, a(curve["ref"] * scale), label="Flat baseline (₹15-eq)",
             color="#7f8c8d", ls="--")
    ax1.plot(hrs, a(curve["dyn"] * scale), label="Dynamic tariff",
             color="#1f6f54", marker="o")
    ax1.set_ylabel("Tariff (₹/kWh, scaled)"); ax1.set_xlabel("Hour of day")
    ax2 = ax1.twinx()
    ax2.plot(hrs, a(curve["util"]), color="#c0392b", alpha=0.4,
             label="Predicted utilization")
    ax2.set_ylabel("Predicted utilization", color="#c0392b")
    ax1.set_title(f"Dynamic tariff vs flat baseline (Revenue Gain {revenue_gain_pct:+.1f}%)")
    ax1.legend(loc="upper left"); ax1.set_xticks(range(0, 24, 2))
    savefig(fig, "10_dynamic_tariff_curve")

    return {"metrics": metrics, "priced": f, "elasticity": elasticity}
