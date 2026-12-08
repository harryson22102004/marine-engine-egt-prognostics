"""CLI for reproducible EGT forecasting experiments."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
from .data import load_csv, make_demo_data
from .modeling import run_forecast


def run(input_path: str | None, demo: bool, output: str, horizon: int, seed: int = 42):
    frame = make_demo_data(seed=seed) if demo else load_csv(input_path)
    result = run_forecast(frame, horizon=horizon, seed=seed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": result["model"], "features": result["feature_names"]}, out / "egt_model.joblib")
    result["predictions"].to_csv(out / "heldout_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(result["metrics"], indent=2), encoding="utf-8")
    return result["metrics"]


def main():
    parser = argparse.ArgumentParser(description="Marine engine EGT prognostics")
    parser.add_argument("--input", help="Mapped CSV telemetry")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.demo and not args.input:
        parser.error("Provide --demo or --input")
    print(json.dumps(run(args.input, args.demo, args.output, args.horizon, args.seed), indent=2))


if __name__ == "__main__":
    main()
