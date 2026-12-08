# EGT forecasting methodology

## Forecasting task

For each engine and cycle t, forecast the mean of the six cylinder exhaust-gas temperatures at t + h, where h is a configurable positive integer horizon. Inputs include the currently observed mean EGT, current operating point (RPM, load, ambient temperature) and historical EGT summaries.

## Leakage controls

Lagged and rolling EGT features are shifted by one sample. Targets are shifted forward within each engine trajectory. Splits are made using complete engine IDs, and no trajectory is present in both training and test sets. The model is never given fault_type as an input feature.

## Baseline

Persistence forecasts the future mean EGT as the latest observed mean. The machine-learning model must be compared with this simple baseline; reporting model MAE without a baseline is incomplete.

## Demo signals

Each synthetic engine receives one scenario: healthy, thermal drift or cylinder imbalance. The generator is intended to exercise feature and evaluation code. Its signal equations are not a validated diesel-engine thermodynamic simulation.

## Recommended validation

Use multiple operating conditions and independently held-out engines. Report MAE and RMSE by load range and scenario, residual autocorrelation, interval coverage, early-warning lead time and false-alarm rate. Avoid tuning on the final held-out engines.

## Safety

Forecasts are research outputs only. They are not a basis for engine control, maintenance or operating restrictions without validation by qualified engineering personnel.
