"""End-to-end orchestration of the OP'26 agentic tariff-optimization pipeline.

    python -m src.pipeline

Runs: preprocessing -> EDA -> Demand Prediction Agent -> Tariff Pricing Agent
-> Monitoring & Learning Agent, writing all figures to outputs/figures/ and all
metric/recommendation CSVs to outputs/csv/.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from . import config, data_prep, eda
from .demand_agent import run_demand_agent
from .tariff_agent import run_tariff_agent
from .monitoring_agent import run_monitoring_agent
from .utils import save_csv

warnings.filterwarnings("ignore")


def _banner(text: str) -> None:
    print("\n" + "=" * 72 + f"\n  {text}\n" + "=" * 72)


def main() -> None:
    run_meta: dict = {}

    _banner("STEP 1/5  Data preprocessing")
    urbanev, ue_meta = data_prep.build_urbanev_base()
    acn_sessions, acn_hourly, acn_meta = data_prep.build_acn_sessions()
    run_meta["urbanev"] = ue_meta
    run_meta["acn"] = acn_meta
    print(f"  UrbanEV: {ue_meta['hourly_rows']} zone-hours, "
          f"{ue_meta['n_zones']} zones, {ue_meta['date_range']}")
    print(f"  ACN: {acn_meta['valid_sessions']} sessions, "
          f"{acn_meta['n_stations']} stations, {acn_meta['date_range']}")
    # Data-quality assertions.
    assert urbanev["utilization"].between(0, 1).all(), "utilization out of [0,1]"
    assert not urbanev[["hour", "count", "price"]].isna().any().any(), "NaNs in core cols"

    _banner("STEP 2/5  Exploratory Data Analysis")
    run_meta["eda"] = eda.run_eda(urbanev, acn_hourly)

    _banner("STEP 3/5  Demand Prediction Agent")
    demand = run_demand_agent(urbanev)
    assert demand["metrics"]["R2"] > 0, "demand model R2 not positive"
    run_meta["demand"] = demand["metrics"]

    _banner("STEP 4/5  Tariff Pricing Agent")
    tariff = run_tariff_agent(demand["forecast"], urbanev)
    run_meta["tariff"] = tariff["metrics"]

    _banner("STEP 5/5  Monitoring & Learning Agent")
    monitoring = run_monitoring_agent(tariff["priced"], tariff["elasticity"])
    run_meta["monitoring"] = monitoring["metrics"]

    # Persist a consolidated run summary (JSON-safe).
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o

    summary_path = config.OUT_DIR / "run_summary.json"
    summary_path.write_text(json.dumps(_clean(run_meta), indent=2, default=str))
    print(f"\n  [json] {summary_path.relative_to(config.ROOT)}")

    # Flat headline-metrics CSV for quick scanning / the deck.
    headline = pd.DataFrame([{
        "demand_RMSE": demand["metrics"]["RMSE"],
        "demand_MAE": demand["metrics"]["MAE"],
        "demand_R2": demand["metrics"]["R2"],
        "revenue_gain_pct": tariff["metrics"]["revenue_gain_pct"],
        "util_before": tariff["metrics"]["util_before"],
        "util_after": tariff["metrics"]["util_after"],
        "offpeak_uplift_pct": tariff["metrics"]["offpeak_uplift_pct"],
        "elasticity": tariff["metrics"]["elasticity"],
        "avg_wait_reduction": monitoring["metrics"]["avg_wait_reduction"],
        "pricing_efficiency_improvement_pct":
            monitoring["metrics"]["efficiency_improvement_pct"],
        "best_policy": monitoring["metrics"]["best_policy"],
    }])
    save_csv(headline, "headline_metrics")

    _banner("DONE — outputs written to outputs/{figures,csv}/ and run_summary.json")


if __name__ == "__main__":
    main()
