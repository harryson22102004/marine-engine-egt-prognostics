"""Demo engine trajectories and schema validation."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

CYLINDERS = [f"egt_cyl_{i}" for i in range(1, 7)]
REQUIRED = ["engine_id", "cycle", "rpm", "load_pct", "ambient_temp_c", *CYLINDERS]
SCENARIOS = ["healthy", "thermal_drift", "cylinder_imbalance"]


def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = frame.copy()
    for col in ["cycle", "rpm", "load_pct", "ambient_temp_c", *CYLINDERS]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out[["cycle", "rpm", "load_pct", "ambient_temp_c", *CYLINDERS]].isna().any().any():
        raise ValueError("Numeric telemetry columns contain missing values")
    if (out.load_pct.lt(0) | out.load_pct.gt(100)).any():
        raise ValueError("load_pct must be in [0, 100]")
    if out.engine_id.isna().any():
        raise ValueError("engine_id cannot be missing")
    out = out.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    return out


def load_csv(path: str | Path) -> pd.DataFrame:
    return validate_frame(pd.read_csv(path))


def make_demo_data(n_engines: int = 90, cycles: int = 220, seed: int = 42) -> pd.DataFrame:
    """Generate run-level scenarios with smooth operating transients."""
    if n_engines < 12 or cycles < 40:
        raise ValueError("Use at least 12 engines and 40 cycles")
    rng = np.random.default_rng(seed)
    frames = []
    for idx in range(n_engines):
        scenario = SCENARIOS[idx % len(SCENARIOS)]
        cycle = np.arange(cycles, dtype=float)
        phase = rng.uniform(0, 2 * np.pi)
        load = np.clip(58 + 21 * np.sin(cycle / 18 + phase) + rng.normal(0, 3, cycles), 10, 98)
        rpm = np.clip(650 + 14.0 * load + 45 * np.sin(cycle / 31 + phase) + rng.normal(0, 12, cycles), 700, 2300)
        ambient = 24 + 4 * np.sin(cycle / 90 + phase) + rng.normal(0, 0.5, cycles)
        base = 255 + 1.35 * load + 0.12 * (rpm - 1500) + 0.65 * (ambient - 25)
        degradation = np.zeros(cycles)
        if scenario == "thermal_drift":
            degradation = 0.075 * cycle + np.maximum(cycle - 100, 0) * 0.035
        cyl = []
        for c in range(6):
            offset = rng.normal(0, 2.0)
            signal = base + degradation + offset + rng.normal(0, 2.2, cycles)
            if scenario == "cylinder_imbalance" and c == (idx % 6):
                signal = signal + 17 + 5 * np.sin(cycle / 14)
            cyl.append(signal)
        data = {
            "engine_id": f"engine_{idx:03d}", "cycle": cycle.astype(int), "rpm": rpm,
            "load_pct": load, "ambient_temp_c": ambient,
            "fault_type": scenario
        }
        data.update({name: values for name, values in zip(CYLINDERS, cyl)})
        frames.append(pd.DataFrame(data))
    return validate_frame(pd.concat(frames, ignore_index=True))
