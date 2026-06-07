"""Exploratory Data Analysis — every figure is labeled and tied to a pricing
implication. Figures are written to outputs/figures/ and a few summary tables
to outputs/csv/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config
from .utils import savefig, save_csv, a


def run_eda(urbanev: pd.DataFrame, acn_hourly: pd.DataFrame) -> dict:
    findings: dict = {}

    # 1) Long-run daily demand trend (network-wide volume & utilization).
    daily = (urbanev.groupby("date")
             .agg(volume=("volume", "sum"),
                  utilization=("utilization", "mean")).reset_index())
    fig, ax1 = plt.subplots(figsize=(11, 5))
    dates = a(pd.to_datetime(daily["date"]))
    ax1.plot(dates, a(daily["volume"]), color="#1f6f54")
    ax1.set_ylabel("Total charging volume (kWh-eq)", color="#1f6f54")
    ax1.set_xlabel("Date")
    ax2 = ax1.twinx()
    ax2.plot(dates, a(daily["utilization"]), color="#c0392b", ls="--")
    ax2.set_ylabel("Mean charger utilization", color="#c0392b")
    ax1.set_title("Long-run demand trend — Shenzhen network (hourly aggregated)")
    savefig(fig, "01_demand_trend_daily")

    # 2) Intraday load curve (weekday vs weekend) — when to surge/discount.
    prof = (urbanev.groupby(["is_weekend", "hour"])["utilization"]
            .mean().reset_index())
    fig, ax = plt.subplots(figsize=(11, 5))
    for wk, lbl, col in [(0, "Weekday", "#1f6f54"), (1, "Weekend", "#e67e22")]:
        sub = prof[prof["is_weekend"] == wk]
        ax.plot(a(sub["hour"]), a(sub["utilization"]), marker="o", label=lbl, color=col)
    ax.axhline(config.SURGE_UTIL, color="#c0392b", ls=":", label="Surge (0.80)")
    ax.axhline(config.DISCOUNT_UTIL, color="#2980b9", ls=":", label="Discount (0.30)")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean utilization")
    ax.set_title("Intraday utilization — weekday vs weekend (pricing windows)")
    ax.set_xticks(range(0, 24, 2)); ax.legend()
    savefig(fig, "02_intraday_weekday_weekend")

    # 3) Peak / shoulder / off-peak volatility — stability of each window.
    vol_stats = (urbanev.groupby("period")["utilization"]
                 .agg(["mean", "std"]).reindex(["offpeak", "shoulder", "peak"]))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(a(vol_stats.index), a(vol_stats["mean"]), yerr=a(vol_stats["std"]),
           capsize=6, color=["#2980b9", "#7f8c8d", "#c0392b"])
    ax.set_ylabel("Utilization (mean ± std)")
    ax.set_title("Demand level & volatility by time-of-day period")
    savefig(fig, "03_period_volatility")
    save_csv(vol_stats.reset_index(), "eda_period_volatility")

    # 4) Zone heterogeneity — CBD vs non-CBD demand signatures.
    cbd = (urbanev.groupby(["CBD", "hour"])["utilization"].mean().reset_index())
    fig, ax = plt.subplots(figsize=(11, 5))
    for c, lbl, col in [(1, "CBD", "#8e44ad"), (0, "Non-CBD", "#16a085")]:
        sub = cbd[cbd["CBD"] == c]
        ax.plot(a(sub["hour"]), a(sub["utilization"]), marker="o", label=lbl, color=col)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean utilization")
    ax.set_title("Spatial heterogeneity — CBD vs non-CBD intraday demand")
    ax.set_xticks(range(0, 24, 2)); ax.legend()
    savefig(fig, "04_cbd_heterogeneity")

    # 5) Price vs demand — empirical elasticity hint (drives the tariff agent).
    samp = urbanev[(urbanev["price"] > 0) & (urbanev["volume"] > 0)]
    if len(samp) > 20000:
        samp = samp.sample(20000, random_state=config.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(a(samp["price"]), a(samp["volume"]), s=4, alpha=0.15, color="#1f6f54")
    ax.set_xlabel("Price (native CNY/kWh)"); ax.set_ylabel("Charging volume")
    ax.set_title("Price vs demand — empirical signal for elasticity")
    ax.set_ylim(0, samp["volume"].quantile(0.99))
    savefig(fig, "05_price_vs_demand")

    # 6) Utilization distribution — share of under/over-utilized zone-hours.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(a(urbanev["utilization"]), bins=40, color="#1f6f54", alpha=0.85)
    ax.axvline(config.SURGE_UTIL, color="#c0392b", ls="--", label="Surge")
    ax.axvline(config.DISCOUNT_UTIL, color="#2980b9", ls="--", label="Discount")
    ax.set_xlabel("Utilization"); ax.set_ylabel("Zone-hour count")
    ax.set_title("Utilization distribution — sizing the pricing opportunity")
    ax.legend()
    savefig(fig, "06_utilization_distribution")
    findings["share_congested"] = float((urbanev["utilization"] > config.SURGE_UTIL).mean())
    findings["share_underused"] = float((urbanev["utilization"] < config.DISCOUNT_UTIL).mean())

    # 7) ACN cross-validation — independent intraday signature (fleet/public).
    acn_prof = acn_hourly.groupby("hour")["sessions"].mean()
    ue_prof = urbanev.groupby("hour")["utilization"].mean()
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(a(ue_prof.index), a(ue_prof.values), color="#1f6f54", marker="o",
             label="UrbanEV utilization")
    ax1.set_ylabel("UrbanEV mean utilization", color="#1f6f54")
    ax2 = ax1.twinx()
    ax2.plot(a(acn_prof.index), a(acn_prof.values), color="#e67e22", marker="s",
             label="ACN sessions/hr")
    ax2.set_ylabel("ACN mean sessions started", color="#e67e22")
    ax1.set_xlabel("Hour of day")
    ax1.set_title("Cross-dataset intraday demand shape (UrbanEV vs ACN)")
    savefig(fig, "07_acn_vs_urbanev_intraday")

    print(f"  [eda] congested zone-hours: {findings['share_congested']:.1%} | "
          f"underused: {findings['share_underused']:.1%}")
    return findings
