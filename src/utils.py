"""Shared helpers: IO, metrics, time-ordered splitting, and plotting setup."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless / no display
import matplotlib.pyplot as plt

from . import config

# Optional seaborn — fall back to plain matplotlib styling if unavailable.
try:  # pragma: no cover - environment dependent
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="talk")
    HAVE_SEABORN = True
except Exception:  # pragma: no cover
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid"
                  in plt.style.available else "ggplot")
    HAVE_SEABORN = False


def a(series) -> np.ndarray:
    """Coerce a pandas Series/Index to a plain ndarray.

    matplotlib 3.5.x cannot index pandas Series directly (``x[:, None]``),
    so every plot argument is wrapped with this before being passed in.
    """
    return np.asarray(series)


def savefig(fig: plt.Figure, name: str) -> None:
    """Save a figure to outputs/figures/<name>.png and close it."""
    path = config.FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {path.relative_to(config.ROOT)}")


def save_csv(df: pd.DataFrame, name: str, index: bool = False) -> None:
    path = config.CSV_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    print(f"  [csv] {path.relative_to(config.ROOT)}  ({len(df)} rows)")


def regression_metrics(y_true, y_pred) -> dict:
    """RMSE, MAE, R^2 — the Demand Prediction Agent metrics from the brief."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def time_ordered_split(df: pd.DataFrame, time_col: str = "timestamp",
                       test_fraction: float = config.TEST_FRACTION):
    """Split chronologically: earliest (1-frac) for train, latest frac for test.

    Prevents look-ahead leakage in a forecasting task.
    """
    cutoff = df[time_col].quantile(1.0 - test_fraction)
    train = df[df[time_col] <= cutoff].copy()
    test = df[df[time_col] > cutoff].copy()
    return train, test, cutoff
