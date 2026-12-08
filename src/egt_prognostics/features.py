"""Causal multi-channel EGT forecasting features."""
from __future__ import annotations
import pandas as pd
from .data import CYLINDERS


def build_supervised(frame: pd.DataFrame, horizon: int = 5) -> tuple[pd.DataFrame, list[str]]:
    if horizon < 1:
        raise ValueError("horizon must be a positive integer")
    x = frame.copy().sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    x["egt_mean"] = x[CYLINDERS].mean(axis=1)
    x["egt_spread"] = x[CYLINDERS].max(axis=1) - x[CYLINDERS].min(axis=1)
    groups = x.groupby("engine_id", sort=False)
    x["egt_mean_lag1"] = groups["egt_mean"].shift(1)
    x["egt_mean_lag3"] = groups["egt_mean"].shift(3)
    x["egt_mean_roll10"] = groups["egt_mean"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    x["egt_std_roll10"] = groups["egt_mean"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).std())
    x["egt_spread_lag1"] = groups["egt_spread"].shift(1)
    x["egt_trend_10"] = groups["egt_mean"].transform(
        lambda s: s.shift(1).diff(9) / 9.0
    )
    x["target_egt_mean"] = groups["egt_mean"].shift(-horizon)
    x["target_cycle"] = groups["cycle"].shift(-horizon)
    feature_names = [
        "rpm", "load_pct", "ambient_temp_c", "egt_mean", "egt_mean_lag1", "egt_mean_lag3",
        "egt_mean_roll10", "egt_std_roll10", "egt_spread_lag1", "egt_trend_10"
    ]
    out = x.dropna(subset=feature_names + ["target_egt_mean"]).copy()
    return out.reset_index(drop=True), feature_names
