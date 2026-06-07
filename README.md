# OP'26 — Agentic AI Dynamic Tariff Optimization for EV Charging Networks

A self-improving, three-agent pipeline that **predicts EV charging demand**,
sets **dynamic per-kWh tariffs**, and **learns from outcomes** to lift revenue,
relieve peak congestion, and stimulate off-peak usage — benchmarked against a
flat **₹15/kWh** baseline.

## Results (held-out test period)

| Agent | Metric | Value |
|-------|--------|-------|
| Demand Prediction | RMSE / MAE / R² | **0.039 / 0.024 / 0.95** |
| Tariff Pricing | Revenue Gain vs ₹15 flat | **+5.8%** |
| Tariff Pricing | Peak utilization (relief) | **0.87 → 0.76** |
| Tariff Pricing | Off-Peak Uplift | **+3.1%** |
| Tariff Pricing | Estimated price elasticity | **−0.39 (inelastic)** |
| Monitoring & Learning | Pricing efficiency (early→late) | **0.93 → 0.94** |
| Monitoring & Learning | Avg. wait-pressure reduction (peaks) | **≈5.3** |

## How to run

```bash
python3 -m venv venv --system-site-packages
./venv/bin/pip install -r requirements.txt   # pandas, numpy, scikit-learn, matplotlib, xgboost (seaborn optional)
./venv/bin/python -m src.pipeline
```

Outputs land in:
- `outputs/figures/` — 11 labeled PNGs (EDA + each agent)
- `outputs/csv/` — metrics, recommendations, and rankings
- `outputs/run_summary.json` — consolidated run record with all assumptions

The pipeline is deterministic (`RANDOM_STATE = 42`) and self-contained; XGBoost
is used if installed, otherwise it falls back to scikit-learn's
`HistGradientBoostingRegressor`.

## Architecture

```
data_prep.py  ─►  eda.py
      │
      ▼
demand_agent.py ─► tariff_agent.py ─► monitoring_agent.py
   (forecast)        (dynamic tariff)     (feedback loop)
```

- **`data_prep.py`** — melts UrbanEV's 5-min wide files to a long
  `timestamp × zone` table, resamples to hourly, joins zone metadata, and
  engineers the brief's economic features (utilization, revenue, queue proxy,
  occupancy density, lags/rolling). Cleans ACN sessions for cross-validation.
- **`demand_agent.py`** — gradient-boosted per-zone-hour utilization forecast
  with a strict time-ordered split; emits utilization, congestion probability,
  and expected load (RMSE/MAE/R²).
- **`tariff_agent.py`** — estimates price elasticity from the data, then maps
  the forecast to bounded surge/discount multipliers; reports Revenue Gain %,
  utilization before/after, and Off-Peak Uplift.
- **`monitoring_agent.py`** — an epsilon-greedy bandit replays the held-out
  days across epochs, scoring each pricing policy on realized revenue + congestion
  relief and converging to the best one (Pricing Efficiency, Wait Reduction,
  Customer Response Rate).

## Datasets

- **UrbanEV (Shenzhen)** — primary. 247 zones × 720 hourly steps (30 days,
  Jun–Jul 2022). Includes a *real* dynamic price series used to estimate elasticity.
- **ACN-Data (Caltech)** — secondary. 14,999 valid sessions (54 stations,
  2018) used for an independent intraday-demand sanity check.

## Assumptions & limitations (transparency)

- **No causal claims.** Elasticity (−0.39) is an associational estimate from
  within-zone/within-hour price variation; the demand response in the
  tariff/monitoring simulation is a *constant-elasticity projection*, not a
  measured experimental effect.
- **Currency scaling.** UrbanEV prices are in native units (~1.0 CNY/kWh). The
  ₹15/kWh baseline is used as the fixed reference; all percentage metrics
  (Revenue Gain, Off-Peak Uplift) are **scale-invariant**, so the result is
  identical in either currency. Absolute ₹ tariffs are linearly scaled for display.
- **Two datasets are geographically unrelated** (Shenzhen vs Caltech); ACN is
  used only for validation, not merged into the model.
- **Queue/wait** is a utilization-derived M/M/1-style *proxy* (occupancy never
  exceeds installed capacity in this data), not observed queue lengths.
- **5-min → hourly** resampling trades fine temporal detail for noise reduction;
  occupancy/price are averaged (levels), volume/duration summed (flows).
- **Missing values:** occupancy/volume/duration NaNs treated as zero activity;
  price gaps forward/back-filled within zone; ACN sessions with non-positive or
  >72h duration dropped as errors. All recorded in `outputs/run_summary.json`.
- This dataset's demand **peaks overnight** and dips midday, so the agent
  surges overnight and discounts midday — counter-intuitive but data-faithful.
