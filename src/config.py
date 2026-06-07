"""Central configuration: paths, constants, and tunable thresholds.

All paths are resolved relative to the project root so the pipeline runs from
anywhere (``python -m src.pipeline``).
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

ACN_DIR = ROOT / "ACN Data_ 25 April 2018 to 16 Dec 2018"
ACN_FILE = ACN_DIR / "acndata_sessions.json.xlsx"

URBANEV_DIR = ROOT / "UrbanEV_ SZ_districts"
URBANEV_FILES = {
    "occupancy": URBANEV_DIR / "occupancy.csv",
    "volume": URBANEV_DIR / "volume.csv",
    "price": URBANEV_DIR / "price.csv",
    "duration": URBANEV_DIR / "duration.csv",
    "time": URBANEV_DIR / "time.csv",
    "information": URBANEV_DIR / "information.csv",
    "stations": URBANEV_DIR / "stations.csv",
}

OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
CSV_DIR = OUT_DIR / "csv"
for _d in (OUT_DIR, FIG_DIR, CSV_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------
# Flat-rate reference baseline mandated by the brief (INR per kWh).
BASELINE_PRICE_INR = 15.0

# UrbanEV native prices sit around ~1.0 (CNY/kWh). We express the dynamic-vs-
# fixed comparison in the dataset's own units, then scale to the INR 15/kWh
# reference for reporting. This factor maps the dataset's mean price -> 15.
# (Documented assumption; comparisons are scale-invariant for Revenue Gain %.)

# Utilization thresholds (fraction of installed chargers occupied).
SURGE_UTIL = 0.80      # above this -> congested -> surge pricing
DISCOUNT_UTIL = 0.30   # below this -> underused -> discount pricing

# Dynamic price multiplier bounds applied to the per-zone reference price.
PRICE_MULT_MIN = 0.70
PRICE_MULT_MAX = 1.50

# Time-of-day buckets (local hour -> period). Used across EDA and agents.
PEAK_HOURS = set(range(8, 11)) | set(range(17, 21))     # morning + evening peaks
OFFPEAK_HOURS = set(range(0, 6)) | {23}                  # overnight
# everything else is "shoulder"

# Modeling
TEST_FRACTION = 0.20   # last 20% of the timeline held out (time-ordered split)
RANDOM_STATE = 42

# Resample rule for UrbanEV (5-min -> hourly to reduce noise).
RESAMPLE_RULE = "1h"


def period_of_hour(hour: int) -> str:
    if hour in PEAK_HOURS:
        return "peak"
    if hour in OFFPEAK_HOURS:
        return "offpeak"
    return "shoulder"
