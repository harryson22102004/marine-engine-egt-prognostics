import numpy as np
import pandas as pd
import pytest
from egt_prognostics.data import make_demo_data, validate_frame
from egt_prognostics.features import build_supervised
from egt_prognostics.modeling import run_forecast, split_by_engine


def test_demo_is_reproducible():
    pd.testing.assert_frame_equal(
        make_demo_data(n_engines=18, cycles=50, seed=7),
        make_demo_data(n_engines=18, cycles=50, seed=7)
    )


def test_schema_rejects_missing_sensor():
    data = make_demo_data(n_engines=18, cycles=50)
    with pytest.raises(ValueError, match="Missing required"):
        validate_frame(data.drop(columns=["egt_cyl_4"]))


def test_target_is_shifted_forward_within_engine():
    data = make_demo_data(n_engines=18, cycles=50)
    supervised, _ = build_supervised(data, horizon=3)
    row = supervised.iloc[0]
    same = data[data.engine_id.eq(row.engine_id)].set_index("cycle")
    assert row.target_cycle == row.cycle + 3
    assert np.isclose(row.target_egt_mean, same.loc[row.cycle + 3, [f"egt_cyl_{i}" for i in range(1, 7)]].mean())


def test_engine_split_has_no_overlap():
    data = make_demo_data(n_engines=18, cycles=50)
    supervised, _ = build_supervised(data, horizon=2)
    train, test = split_by_engine(supervised)
    assert set(train.engine_id).isdisjoint(set(test.engine_id))


def test_end_to_end_forecast_outputs_finite_metrics():
    data = make_demo_data(n_engines=30, cycles=70)
    result = run_forecast(data, horizon=4)
    for key in ["mae", "rmse", "r2", "persistence_mae"]:
        assert np.isfinite(result["metrics"][key])
    assert result["metrics"]["test_engine_count"] > 0
