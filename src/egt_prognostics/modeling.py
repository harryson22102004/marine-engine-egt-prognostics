"""Engine-group-aware EGT forecast benchmark."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from .features import build_supervised


def split_by_engine(frame: pd.DataFrame, seed: int = 42):
    summary = frame.groupby("engine_id")["fault_type"].agg(lambda s: s.mode().iloc[0])
    train_ids, test_ids = train_test_split(
        summary.index.to_numpy(), test_size=0.25, random_state=seed, stratify=summary.to_numpy()
    )
    return frame[frame.engine_id.isin(train_ids)].copy(), frame[frame.engine_id.isin(test_ids)].copy()


def run_forecast(frame: pd.DataFrame, horizon: int = 5, seed: int = 42) -> dict:
    supervised, feature_names = build_supervised(frame, horizon=horizon)
    train, test = split_by_engine(supervised, seed=seed)
    x_train, y_train = train[feature_names], train["target_egt_mean"]
    x_test, y_test = test[feature_names], test["target_egt_mean"]
    model = HistGradientBoostingRegressor(
        max_iter=220, learning_rate=0.06, max_leaf_nodes=20,
        l2_regularization=1.0, random_state=seed
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    persistence = test["egt_mean_lag1"].to_numpy()
    metrics = {
        "horizon_cycles": int(horizon),
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2": float(r2_score(y_test, pred)),
        "persistence_mae": float(mean_absolute_error(y_test, persistence)),
        "persistence_rmse": float(np.sqrt(mean_squared_error(y_test, persistence))),
        "train_engine_count": int(train.engine_id.nunique()),
        "test_engine_count": int(test.engine_id.nunique())
    }
    predictions = test[["engine_id", "cycle", "target_cycle", "fault_type"]].copy()
    predictions["actual_egt_c"] = y_test.to_numpy()
    predictions["predicted_egt_c"] = pred
    predictions["persistence_egt_c"] = persistence
    predictions["error_c"] = predictions["actual_egt_c"] - predictions["predicted_egt_c"]
    return {"model": model, "feature_names": feature_names, "metrics": metrics, "predictions": predictions}
