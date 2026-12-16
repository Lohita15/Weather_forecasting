# Weather Trend Forecasting - Global Weather Repository

> **PM Accelerator mission.** By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future PM leaders. This is the PM Accelerator motto, as we grant aspiring and experienced PMs what they need most – Access. We introduce you to industry leaders, surround you with the right PM ecosystem, and discover the new world of AI product management skills.

Technical assessment: forecasting and analysing global daily weather. Both the **basic** and **advanced** requirements are completed.
The full write-up, with every figure and table, is in **[REPORT.md](REPORT.md)** (also as self-contained [REPORT.html](REPORT.html)).

## Highlights

| Result | Value |
|---|---|
| Data after cleaning | 170,662 rows, 227 locations, 186 countries, 2024-05-16 to 2026-10-13 |
| Hidden data problem found | local snapshot hour drifts 13.1h -> 8.9h, faking a -1.9 °C/yr "cooling"; a leak-free correction reduces it to -0.56 °C/yr |
| 90-day temperature forecast (held-out last 90 days) | equal-weight ensemble RMSE 0.68 °C, MAE 0.57 °C, MAPE 2.4%, R2 0.59; best single model LightGBM RMSE 0.65 °C; naive RMSE 1.92 °C |
| 1-day-ahead temperature forecast | ensemble RMSE 0.28 °C, R2 0.93 (persistence RMSE 0.30 °C) |
| Precipitation | no skill beyond climatology (R2 ~ 0) - reported honestly |
| Forward forecast | issued with data through 2026-10-13 (window 14 Oct 2026 - 11 Jan 2027); most of the window has already elapsed, so it is labelled as an issued-in-the-past forecast and can be scored on newer data |
| Air quality | Rain is associated with approximately 25% lower PM2.5 concentrations in 88% of observed locations (an association, not a causal estimate); weather + geography explain R2 0.50 of log-PM2.5 |
| Spatial | Moran's I 0.63 (temperature); 6 climate regimes by k-means |

## What is covered

**Basic:** data cleaning (missing values, impossible values/outliers, normalisation/scaling), EDA with temperature and precipitation visualisations, forecasting with several metrics (MAE, RMSE, MAPE, R2, bias) using `last_updated` as the time axis.

**Advanced:** anomaly detection (Z-score, IQR, Isolation Forest + consensus), five forecasting models + two ensembles with walk-forward validation, climate analysis, air-quality/environmental impact, feature importance (LightGBM gain, permutation, SHAP, mutual information, Spearman), spatial analysis (maps, Moran's I, k-means regimes) and geographic patterns by country/continent.

## Repository layout

```
run_all.py              one command to reproduce everything
requirements.txt
REPORT.md / REPORT.html the report (mission statement on top)
DEMO_SCRIPT.md          outline for the 1-2 minute demo video
src/                    clean.py, eda.py, anomaly.py, forecast.py, advanced.py, build_report.py, export_html.py,
                        score_saved_forecast.py (optional: score the archived forecast on newer data)
data/raw/               put GlobalWeatherRepository.csv here (not committed)
data/processed/         cleaned dataset + meta.json (generated)
outputs/figures/        PNG figures
outputs/tables/         every metric/table quoted in the report (CSV); archive/ holds dated forward forecasts
assets/                 world country outlines (GeoJSON) for the maps
```

## How to run

```bash
pip install -r requirements.txt
# download "Global Weather Repository" from Kaggle (nelgiriyewithana/global-weather-repository)
# and place GlobalWeatherRepository.csv in data/raw/
python run_all.py
```
Python 3.10+; runs on a single CPU core, no GPU. Individual stages can be run from `src/` in the order shown in `run_all.py`.
On Windows, if you see a `UnicodeEncodeError`, run `set PYTHONUTF8=1` (cmd) or `$env:PYTHONUTF8="1"` (PowerShell) first.

## Methodology in brief

1. **Cleaning** - parse `dd-mm-yy HH:MM` timestamps; harmonise mixed-language country names; key locations by `country | location`; drop corrupted/sparse locations and duplicates; set impossible values and `-9999` sentinels to missing and interpolate within location; flag and repair a corrupted collection day (2026-08-17); remove the snapshot-hour (diurnal) artefact; `log1p` the skewed air-quality variables.
2. **Series construction** - global daily mean over a stable panel of 182 locations observed on >= 95% of days. No value is interpolated from future observations; short gaps are forward-filled.
3. **Forecasting** - walk-forward validation (three 90-day folds; the last fold is the untouched test). Models: Naive, Seasonal-Naive, Harmonic regression, SARIMAX + Fourier, LightGBM; ensembles: equal-weight and NNLS-stacked. Also one-day-ahead and a forward 90-day forecast.
4. **Advanced analyses** - see the report.

### Leakage controls

* The diurnal correction is estimated **only from data before the first evaluation window** (last 270 days are never used to fit it) and then applied to all rows.
* **Imputation is causal:** missing values are forward-filled within each location (past values only); any remaining gaps use *training-period* location/global medians. No bidirectional interpolation and no full-record statistics.
* **The corrupted-day detector is causal:** trailing 7-observation reference per location, and a threshold calibrated on training dates only. It flags exactly one day (2026-08-17).
* Days whose temperature was repaired by imputation, or that were under-covered, are **excluded from scoring**.
* Ensemble weights come from folds 1-2 only; hyper-parameters were not tuned on the test fold; the feature-importance split uses the same cutoff.
* An earlier version fitted the correction on the whole record and looked better (90-day ensemble RMSE ~0.47 °C); that gain came from test-period information, so it was removed.
* Making imputation and detection causal changed the headline 90-day RMSE by less than 0.002 °C, i.e. the earlier leakage had a negligible effect on the numbers, but the pipeline no longer depends on it.
* Remaining caveats: stable-panel membership and the dropping of locations with <30 observations use observation counts over the whole record (not values); the anomaly analysis is descriptive and uses a centred window by design; equal weights for the forward forecast were chosen after seeing that stacking underperformed.

### The forward forecast

The 90-day forward forecast was **issued with data through 2026-10-13** (14 Oct 2026 - 11 Jan 2027), so much of its window may already have passed. It is best read as a pseudo-prospective test. To score it for real: download a newer Kaggle snapshot, put it in `data/raw/`, copy the archived forecast somewhere safe (a dated copy is kept in `outputs/tables/archive/`), re-run `clean.py` and `eda.py`, then run `python src/score_saved_forecast.py`. Only observations after the issue date are scored. Re-running the full pipeline on newer data regenerates a new forecast from the new end date.

## Honest caveats

* The record is 2.4 years: no climate-trend claims are made; apparent negative trends are interpreted as residual measurement drift.
* Most countries are represented by one (capital) city, so country-level results are city-level.
* The ensemble is a robust hedge, not the best model on every fold (see report section 6); all seasonal models over-predict slightly on the test window because of residual drift.
