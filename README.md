# Marine Engine EGT Prognostics

A reproducible Python project for forecasting exhaust-gas temperature (EGT) from multivariate engine telemetry and evaluating early-warning behaviour on independent engine runs.

## Implemented workflow

- Deterministic multi-engine synthetic telemetry with RPM, load, ambient temperature and six cylinder EGT channels.
- Explicit healthy, thermal-drift and cylinder-imbalance scenarios.
- Causal lag, rolling mean, rolling variability and trend features.
- Future EGT target at a configurable forecast horizon.
- Engine-group train/test split to prevent windows from the same engine leaking across partitions.
- Naive persistence baseline and Random Forest regressor.
- MAE, RMSE, R-squared and per-engine prediction output.
- Forecast dashboard, unit tests, methodological notes and CI.

## Data scope

The included demonstration generator creates **synthetic** traces. It is designed to test the software and forecasting protocol, not to claim engine performance or represent Rolls-Royce measurements.

For real-world research, review the open marine-engine EGT work at https://github.com/MonoHaru/EGT-MEPro and its cited publication. That upstream repository is a research reference, not this project's code or data. Review its terms and the originating dataset conditions before any reuse. The CSV loader here expects the schema documented below; create an explicit mapping and preserve sensor units and sampling intervals when adapting external data.

## Quick start

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m egt_prognostics.pipeline --demo --horizon 5 --output artifacts
pytest -q
streamlit run app.py
~~~

Run on your own mapped telemetry:

~~~bash
python -m egt_prognostics.pipeline --input data/marine_engine_runs.csv --horizon 5
~~~

## CSV schema

Required: engine_id, cycle, rpm, load_pct, ambient_temp_c, egt_cyl_1, egt_cyl_2, egt_cyl_3, egt_cyl_4, egt_cyl_5, egt_cyl_6. Optional target metadata: fault_type. The forecast target is the mean cylinder EGT at cycle t + horizon. Rows must represent one engine trajectory, ordered by cycle. This project does not infer the physical meaning or units of an unfamiliar column.

## Validation protocol

1. Reserve complete engine IDs for testing.
2. For each engine, build predictors only from cycle t and earlier data.
3. Set the regression target to mean EGT at t + horizon.
4. Fit the regressor on training engines only.
5. Compare against persistence (the current observed mean EGT).
6. Report errors on held-out engines and inspect them by engine and fault scenario.

This project demonstrates predictive analytics, not fault-cause identification. A low forecast error does not prove that a fault can be diagnosed. The synthetic scenario labels are provided for stratified grouping and analysis, not used as forecasting predictors.

## Next experiments

Compare linear regression, ExtraTrees, gradient boosting and sequence models; quantify prediction intervals; test variable operating regimes; analyse residual autocorrelation; report early-warning lead time and false-alarm rate; benchmark inference latency; and validate against independent measured engines.

## Safety note

Research prototype only. It is not an engine control, alarm or maintenance-authorisation system. Do not connect it to live equipment or use it for safety decisions without engineering validation.
