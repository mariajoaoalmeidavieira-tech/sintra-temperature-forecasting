# Temperature Forecasting in Sintra

Group 23 – Intelligent Automation 2026/27 (MEM, 1st semester)

Supervised learning project: predict the **next-day maximum temperature** in Sintra (38.80° N, 9.38° W)
from the weather observed up to day *t*. Several methods from the course are compared against a
persistence baseline (tomorrow's maximum = today's maximum).

## Data

- Source: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), daily values
- Period: 1 January 2012 – 31 December 2025 (5,114 days)
- Variables: maximum, minimum and mean temperature, relative humidity, sea-level pressure,
  maximum wind speed, dominant wind direction, precipitation
- `sintra_daily_raw.csv` is the dataset used for all results (downloaded by notebook 01)

## Method

- **Features (25):** today's observations, lagged maximum temperature (1–6 days), lags of humidity,
  pressure and wind, a 7-day rolling mean, pressure tendency, and sine/cosine of wind direction and day of year.
  Only information available up to day *t* is used.
- **Split:** the last 365 days (31 Dec 2024 – 30 Dec 2025) are the test set, used only once.
- **Validation:** 5-fold expanding-window time-series cross-validation (`TimeSeriesSplit`) on 2012–2024, no shuffling.
  Scaling and PCA are fitted on the training part of each fold only.
- **Models:** persistence baseline, multiple linear regression, forward stepwise selection,
  PCA + linear regression, Ridge, Lasso, random forest and a multilayer perceptron.
- **Metrics:** MAE, RMSE and R².

## Repository contents

| File | Description | Author |
|---|---|---|
| `01_data_and_baseline.ipynb` | Data download, cleaning, feature engineering, baseline and linear regression | Maria & João |
| `02_feature_selection_pca_rf.ipynb` | Forward stepwise selection, PCA + linear regression, random forest | Maria |
| `02b_ridge_lasso_mlp.ipynb` | Ridge, Lasso and multilayer perceptron | João |
| `03_final_evaluation.ipynb` | Final training on 2012–2024, single evaluation on the 2025 test year, error analysis | Maria & João |
| `sintra_daily_raw.csv` | Raw daily data from Open-Meteo | – |
| `results_maria.csv`, `results_joao.csv` | Cross-validation results (training data only) | – |
| `results_test.csv` | Test-year results for all models | – |

## How to run

1. Install the requirements (Python 3.10+):
   ```
   pip install numpy pandas matplotlib scikit-learn requests jupyter
   ```
2. Open Jupyter in this folder and run each notebook with **Kernel → Restart & Run All**, in this order:

   | Step | Notebook | Needs | Produces | Time |
   |---|---|---|---|---|
   | 1 | `01_data_and_baseline` | internet connection | `sintra_daily_raw.csv` | < 1 min |
   | 2 | `02_feature_selection_pca_rf` | `sintra_daily_raw.csv` | `results_maria.csv` | ~3–5 min |
   | 3 | `02b_ridge_lasso_mlp` | `sintra_daily_raw.csv` | `results_joao.csv` | ~2 min |
   | 4 | `03_final_evaluation` | the three files above | `results_test.csv` | ~1 min |

   Steps 2 and 3 are independent. Step 1 can be skipped: the CSV in the repository is the version used
   in the report (re-downloading may change the numbers slightly if Open-Meteo updates its archive).

3. The hyperparameters chosen in notebooks 02 and 02b are written by hand in notebook 03.
   If you change them, update notebook 03 as well.

## Main results (test year 2025)

| Model | MAE (°C) | RMSE (°C) | R² | MAE vs persistence |
|---|---|---|---|---|
| Random forest | 1.55 | 2.15 | 0.84 | −13.0% |
| Multilayer perceptron | 1.56 | 2.11 | 0.85 | −12.8% |
| Linear regression (forward selection, 15 features) | 1.61 | 2.19 | 0.83 | −10.0% |
| PCA + linear regression (22 components) | 1.61 | 2.18 | 0.84 | −10.0% |
| Ridge | 1.61 | 2.18 | 0.84 | −9.9% |
| Linear regression (all features) | 1.61 | 2.18 | 0.84 | −9.9% |
| Lasso | 1.61 | 2.20 | 0.83 | −9.7% |
| Persistence baseline | 1.78 | 2.47 | 0.79 | – |

## Known limitations

- Open-Meteo provides gridded model data, not station measurements. Its default ("best match") series
  combines ERA5/ERA5-Land with the 9 km ECMWF IFS analysis from 2017 onwards, which makes the data
  noticeably more variable from 2017. The `models=era5_seamless` option of the API gives a consistent series.
- The forward-selection order was chosen with the same cross-validation used to score it, so its CV error is slightly optimistic.

## AI use

AI tools were used for guidance, code review and parts of the code, as declared in the final report.
