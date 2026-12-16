# Weather Trend Forecasting - Global Weather Repository

> **PM Accelerator mission.** By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future PM leaders. This is the PM Accelerator motto, as we grant aspiring and experienced PMs what they need most – Access. We introduce you to industry leaders, surround you with the right PM ecosystem, and discover the new world of AI product management skills.

Technical assessment for PM Accelerator: forecasting and analysing global daily weather from the Kaggle *Global Weather Repository*. **Both the basic and advanced tracks are completed.**

**[Full report](REPORT.md)** | [HTML report](REPORT.html) | Run everything: `python run_all.py`

## Results at a glance

| Topic | Result |
|---|---|
| Data | 170,662 rows after cleaning, 227 locations, 186 countries, 2024-05-16 to 2026-10-13 |
| Key data problem found | The average local snapshot hour drifts from 13.1h (2024) to 8.9h (2026), faking a -1.9 °C/yr cooling in raw temperature; a leak-free diurnal correction reduces the residual drift to -0.56 °C/yr |
| 90-day temperature forecast (held-out last 90 days) | LightGBM: RMSE 0.652 °C (lowest single model); equal-weight ensemble: RMSE 0.679 °C, MAE 0.570 °C, R2 0.60; naive baseline: RMSE 1.92 °C |
| 1-day-ahead temperature forecast | Ensemble RMSE 0.285 °C vs 0.300 °C for persistence (about 5% lower), R2 0.93 |
| Precipitation forecast | No skill beyond climatology (R2 about 0) |
| Anomalies | 2.4% of observations flagged by at least two of three detectors |
| Air quality | Rain is associated with approximately 25% lower PM2.5 concentrations in 88% of observed locations (association, not causation) |
| Spatial | Moran's I 0.63 for temperature; 6 climate regimes |

**LightGBM achieved the lowest individual-model RMSE of 0.652 °C, while the equal-weight ensemble achieved 0.679 °C and provided a competitive alternative.** The ensemble has the lowest *average* RMSE across the three walk-forward folds (0.841 °C vs 0.950 °C for LightGBM), but it wins 0 of 3 individual folds - it is best read as a robust hedge, not the most accurate model.

![Temperature: 90-day-ahead forecasts on the held-out last 90 days (the gap is an excluded corrupted day).](outputs/figures/fc_01_multistep_temperature.png)
<sub>Temperature: 90-day-ahead forecasts on the held-out last 90 days (the gap is an excluded corrupted day).</sub>


## Workflow

```mermaid
flowchart LR
    A["Kaggle CSV<br/>171k rows, 227 cities"] --> B["clean.py<br/>cleaning, causal imputation,<br/>diurnal correction"]
    B --> C["eda.py<br/>trends, correlations"]
    B --> D["anomaly.py<br/>3 detectors + consensus"]
    B --> E["forecast.py<br/>5 models + 2 ensembles<br/>walk-forward validation"]
    B --> F["advanced.py<br/>climate, air quality,<br/>SHAP, spatial"]
    C --> G[("outputs/<br/>figures + tables")]
    D --> G
    E --> G
    F --> G
    G --> H["REPORT.md / .html"]
    G --> I["README.md"]
```

## Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Data handling | Pandas, NumPy, SciPy, PyArrow, pycountry-convert |
| Modelling | Scikit-learn (Isolation Forest, k-means, Ridge, permutation importance), LightGBM, Statsmodels (SARIMAX) |
| Explainability | SHAP |
| Visualisation | Matplotlib, Seaborn |
| Reporting | Markdown (generated REPORT.md / REPORT.html / README.md) |

## What is covered

| Track | Covered | Script |
|---|---|---|
| Basic | Cleaning, outliers, scaling; EDA with temperature and precipitation plots; forecasting with MAE, RMSE, MAPE, R2, bias on `last_updated` | `clean.py`, `eda.py`, `forecast.py` |
| Advanced | Anomaly detection; 5 models compared + ensembles | `anomaly.py`, `forecast.py` |
| Advanced | Climate analysis; air quality vs weather; feature importance (5 techniques); spatial analysis and geographic patterns | `advanced.py` |
| Deliverable | Mission statement shown here and in the report; `requirements.txt`; one-command run | this file, `REPORT.md`, `run_all.py` |

## Forecast results

The models are Naive, Seasonal-Naive, Harmonic regression, SARIMAX, LightGBM, and equal-weight / stacked ensembles. Settings, per-fold results, 1-day and precipitation tables, and the raw-vs-corrected comparison are in **[REPORT.md, section 6](REPORT.md)**.

90-day temperature forecast on the untouched last 90 days (2026-07-16 to 2026-10-13):

| model | RMSE | MAE | R2 | Bias |
|---|---|---|---|---|
| Naive | 1.922 | 1.607 | -2.236 | 1.598 |
| SeasonalNaive | 0.756 | 0.634 | 0.499 | 0.493 |
| Harmonic | 0.843 | 0.756 | 0.377 | 0.753 |
| SARIMAX | 0.822 | 0.734 | 0.408 | 0.730 |
| LightGBM | 0.652 | 0.531 | 0.627 | 0.160 |
| Ensemble_Avg | 0.679 | 0.570 | 0.596 | 0.534 |
| Ensemble_Stacked | 0.838 | 0.751 | 0.384 | 0.748 |

*Bias = mean(forecast - actual) in °C. Seasonal models over-predict because of residual drift left after a leak-free correction. NNLS stacking did not help, so equal weights are used.*

**Forward forecast.** Issued with data through 2026-10-13 (window 2026-10-14 to 2027-01-11), so most of it has already elapsed; it is a pseudo-prospective forecast. `src/score_saved_forecast.py` scores it against newer data (see REPORT.md).

## Data quality and leakage controls

* Fixed: mixed-language country names, impossible values and sentinels, a corrupted collection day (2026-08-17) and the snapshot-hour drift.
* The diurnal correction is fitted only on data before 2026-01-16; imputation and corrupted-day detection use past information and training-period statistics only; repaired days are excluded from scoring; ensemble weights come from folds 1-2 only.
* Caveats: stable-panel selection uses observation counts over the whole record; equal weights for the forward forecast were chosen after seeing that stacking underperformed. Details in the report.

## Quick start

```bash
pip install -r requirements.txt
# download "Global Weather Repository" from Kaggle (nelgiriyewithana/global-weather-repository)
# and place GlobalWeatherRepository.csv in data/raw/
python run_all.py
```
Python 3.10+, one CPU core, no GPU. On Windows use a regular Python install (not an embedded one such as LibreOffice's); if you see a `UnicodeEncodeError`, set `$env:PYTHONUTF8="1"` first.

```
run_all.py  requirements.txt  project_info.json   one-command run, dependencies, author/video info
src/        clean, eda, anomaly, forecast, advanced, build_report, export_html, build_readme, score_saved_forecast
data/       raw/ (put the CSV here), processed/ (generated)
outputs/    figures/ (36 PNGs), tables/ (every metric, CSV), archive/ (dated forecasts)
REPORT.md / REPORT.html / DEMO_SCRIPT.md
```

## Limitations

* The record is 2.4 years, so no climate-trend claims are made; apparent negative trends are read as residual measurement drift.
* Most countries are represented by one capital city; forecasts are for the global (panel) mean.
* Next steps: city-level panel forecasting, probabilistic intervals, exogenous drivers.
