"""Data preprocessing for the OP'26 dynamic-tariff pipeline.

Produces two cleaned, feature-engineered bases:

* ``build_urbanev_base()``  -> primary modeling table (long: timestamp x zone)
* ``build_acn_sessions()``  -> secondary session-level / hourly-utilization table

Design decisions and missing-value handling are documented inline and surfaced
in the returned ``meta`` dict so the pipeline can report them transparently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# UrbanEV (primary)
# ---------------------------------------------------------------------------
def _load_wide(path, value_name: str) -> pd.DataFrame:
    """Load a wide UrbanEV file (timestamp + one column per zone) -> long."""
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "row"})
    long = df.melt(id_vars="row", var_name="zone", value_name=value_name)
    long["zone"] = long["zone"].astype(str)
    return long


def _build_time_index() -> pd.DataFrame:
    """UrbanEV ships timestamps as a separate component table (5-min steps)."""
    t = pd.read_csv(config.URBANEV_FILES["time"])
    t.columns = [c.strip().lstrip("﻿") for c in t.columns]
    ts = pd.to_datetime(
        dict(year=t["year"], month=t["month"], day=t["day"],
             hour=t["hour"], minute=t["minute"], second=t["second"])
    )
    return pd.DataFrame({"row": np.arange(len(ts)), "timestamp": ts.values})


def load_information() -> pd.DataFrame:
    """Zone metadata: charger counts, fast/slow split, area, location, CBD."""
    info = pd.read_csv(config.URBANEV_FILES["information"])
    # Wide time-series files are keyed by `grid` id (102, 105, ...), not `num`.
    info = info.rename(columns={"grid": "zone", "la": "lat", "lon": "lon"})
    info["zone"] = info["zone"].astype(str)
    # `count` is installed charger capacity per zone -> denominator for utilization.
    info["fast_ratio"] = np.where(info["count"] > 0,
                                  info["fast_count"] / info["count"], 0.0)
    return info


def build_urbanev_base() -> tuple[pd.DataFrame, dict]:
    """Unified long table at hourly granularity with economic features."""
    meta: dict = {"dataset": "UrbanEV (Shenzhen)", "assumptions": []}

    # 1) Melt the four 5-min wide series and attach real timestamps.
    occ = _load_wide(config.URBANEV_FILES["occupancy"], "occupancy")
    vol = _load_wide(config.URBANEV_FILES["volume"], "volume")
    pri = _load_wide(config.URBANEV_FILES["price"], "price")
    dur = _load_wide(config.URBANEV_FILES["duration"], "duration")

    # The first data column of each wide file is the 1-based step index.
    # Map it to timestamps via the time component table (rows are 0-based).
    tindex = _build_time_index()

    base = occ.merge(vol, on=["row", "zone"]).merge(
        pri, on=["row", "zone"]).merge(dur, on=["row", "zone"])
    # occupancy.csv first column is "timestamp" holding the 1..N step id.
    base["row"] = base["row"].astype(int) - 1  # -> 0-based to match time table
    base = base.merge(tindex, on="row", how="left").drop(columns="row")
    meta["raw_5min_rows"] = int(len(base))

    # 2) Missing values: price gaps forward/back-filled within a zone (price is
    #    sticky); occupancy/volume/duration NaNs are genuine zeros (no activity).
    base = base.sort_values(["zone", "timestamp"])
    base["price"] = base.groupby("zone")["price"].ffill().bfill()
    for c in ("occupancy", "volume", "duration"):
        base[c] = base[c].fillna(0.0)
    meta["assumptions"].append(
        "Occupancy/volume/duration NaNs treated as 0 (no activity); price gaps "
        "forward/back-filled within zone (tariffs are sticky).")

    # 3) Resample 5-min -> hourly to cut sensor noise (sum flows, mean levels).
    base = base.set_index("timestamp")
    hourly = (base.groupby("zone")
              .resample(config.RESAMPLE_RULE)
              .agg(occupancy=("occupancy", "mean"),
                   volume=("volume", "sum"),
                   duration=("duration", "sum"),
                   price=("price", "mean"))
              .reset_index())
    meta["assumptions"].append(
        "5-min -> hourly: occupancy/price averaged (levels), volume/duration "
        "summed (flows).")

    # 4) Join zone metadata and engineer the brief's economic features.
    info = load_information()
    hourly = hourly.merge(
        info[["zone", "count", "fast_count", "slow_count", "area",
              "lat", "lon", "CBD", "fast_ratio"]],
        on="zone", how="left")

    cap = hourly["count"].replace(0, np.nan)
    hourly["utilization"] = (hourly["occupancy"] / cap).clip(0, 1).fillna(0)
    # Congestion/queue pressure: occupancy beyond the surge threshold. Raw
    # overflow (occupancy>count) never occurs here, so we measure how far into
    # the high-utilization band a zone sits — the signal the wait-time metric uses.
    hourly["queue_proxy"] = (hourly["occupancy"]
                             - config.SURGE_UTIL * hourly["count"]).clip(lower=0)
    hourly["occupancy_density"] = hourly["occupancy"] / hourly["area"].replace(0, np.nan)
    hourly["revenue"] = hourly["volume"] * hourly["price"]          # native units
    hourly["price_per_kwh"] = hourly["price"]

    # 5) Temporal features used by EDA and the demand agent.
    ts = hourly["timestamp"]
    hourly["hour"] = ts.dt.hour
    hourly["dow"] = ts.dt.dayofweek
    hourly["is_weekend"] = (hourly["dow"] >= 5).astype(int)
    hourly["period"] = hourly["hour"].map(config.period_of_hour)
    hourly["date"] = ts.dt.date

    # Lags & rolling stats (per zone) — key predictors for forecasting.
    g = hourly.sort_values(["zone", "timestamp"]).groupby("zone")
    hourly["util_lag1"] = g["utilization"].shift(1)
    hourly["util_lag24"] = g["utilization"].shift(24)
    hourly["util_roll24"] = (g["utilization"].shift(1)
                             .rolling(24, min_periods=1).mean()
                             .reset_index(level=0, drop=True))
    hourly["vol_lag1"] = g["volume"].shift(1)
    hourly["vol_lag24"] = g["volume"].shift(24)

    meta["hourly_rows"] = int(len(hourly))
    meta["n_zones"] = int(hourly["zone"].nunique())
    meta["date_range"] = (str(ts.min()), str(ts.max()))
    return hourly, meta


# ---------------------------------------------------------------------------
# ACN (secondary / validation)
# ---------------------------------------------------------------------------
_ACN_ARTIFACT_COLS = ["_meta", "_items", "_id", "start", "end", "min_kWh",
                      "site", "userInputs", "userID.1"]


def build_acn_sessions() -> tuple[pd.DataFrame, dict]:
    """Clean ACN session table + per-station hourly utilization view."""
    meta: dict = {"dataset": "ACN-Data (Caltech)", "assumptions": []}
    df = pd.read_excel(config.ACN_FILE)
    meta["raw_rows"] = int(len(df))

    df = df.drop(columns=[c for c in _ACN_ARTIFACT_COLS if c in df.columns],
                 errors="ignore")
    df = df[df["sessionID"].notna()].copy()  # drop JSON-wrapper artifact rows
    meta["valid_sessions"] = int(len(df))

    for c in ("connectionTime", "disconnectTime", "doneChargingTime"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    # Convert to site-local time (Caltech).
    tz = df["timezone"].dropna().iloc[0] if "timezone" in df else "America/Los_Angeles"
    for c in ("connectionTime", "disconnectTime", "doneChargingTime"):
        df[c] = df[c].dt.tz_convert(tz)

    df["session_hours"] = (
        df["disconnectTime"] - df["connectionTime"]).dt.total_seconds() / 3600
    df["charge_hours"] = (
        df["doneChargingTime"] - df["connectionTime"]).dt.total_seconds() / 3600
    df["idle_hours"] = (df["session_hours"] - df["charge_hours"]).clip(lower=0)

    # Drop impossible durations (documented).
    before = len(df)
    df = df[(df["session_hours"] > 0) & (df["session_hours"] < 72)]
    meta["dropped_bad_duration"] = int(before - len(df))
    meta["assumptions"].append(
        "Dropped sessions with non-positive or >72h duration as data errors.")

    df["energy_rate_kw"] = np.where(df["charge_hours"] > 0,
                                    df["kWhDelivered"] / df["charge_hours"], np.nan)
    df["hour"] = df["connectionTime"].dt.hour
    df["dow"] = df["connectionTime"].dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["date"] = df["connectionTime"].dt.date

    # Per-station hourly utilization view (sum of active charging hours / station
    # capacity per hour). Used for EDA cross-validation of demand shape.
    n_stations = df["stationID"].nunique()
    hourly = (df.set_index("connectionTime")
              .groupby([pd.Grouper(freq="1h"), "stationID"])
              .agg(sessions=("sessionID", "count"),
                   kwh=("kWhDelivered", "sum"),
                   charge_hours=("charge_hours", "sum"))
              .reset_index()
              .rename(columns={"connectionTime": "timestamp"}))
    hourly["hour"] = hourly["timestamp"].dt.hour
    hourly["dow"] = hourly["timestamp"].dt.dayofweek
    hourly["is_weekend"] = (hourly["dow"] >= 5).astype(int)

    meta["n_stations"] = int(n_stations)
    meta["date_range"] = (str(df["connectionTime"].min()),
                          str(df["connectionTime"].max()))
    return df, hourly, meta
