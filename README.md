# Weather Trend Forecasting - Global Weather Repository

> **PM Accelerator mission.** By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future PM leaders. This is the PM Accelerator motto, as we grant aspiring and experienced PMs what they need most – Access. We introduce you to industry leaders, surround you with the right PM ecosystem, and discover the new world of AI product management skills.

Technical assessment for PM Accelerator: forecasting and analysing global daily weather from the Kaggle *Global Weather Repository*.
**Both the basic and the advanced tracks are completed.** The full write-up with every figure and table is in **[REPORT.md](REPORT.md)** (also a self-contained [REPORT.html](REPORT.html)).

**Demo video:** _add your link here_ &nbsp;|&nbsp; **Report:** [REPORT.md](REPORT.md) &nbsp;|&nbsp; **Run everything:** `python run_all.py`

---

## Contents
1. [Results at a glance](#1-results-at-a-glance)
2. [Assessment requirements checklist](#2-assessment-requirements-checklist)
3. [Data and cleaning](#3-data-and-cleaning)
4. [Forecasting - every model used](#4-forecasting---every-model-used)
5. [Forecast results](#5-forecast-results)
6. [Forward forecast](#6-forward-forecast)
7. [Other analyses](#7-other-analyses)
8. [Leakage controls](#8-leakage-controls)
9. [Repository layout and how to run](#9-repository-layout-and-how-to-run)
10. [Limitations and next steps](#10-limitations-and-next-steps)

---

## 1. Results at a glance

| Topic | Result |
|---|---|
| Data | 170,662 rows after cleaning, 227 locations, 186 countries, 2024-05-16 to 2026-10-13 |
| Key data problem found | The average **local snapshot hour drifts from 13.1h (2024) to 8.9h (2026)**, faking a -1.9 °C/yr cooling in raw temperature. A leak-free diurnal correction reduces the residual drift to -0.56 °C/yr |
| 90-day temperature forecast (held-out last 90 days) | Ensemble **RMSE 0.68 °C, MAE 0.57 °C, MAPE 2.4%, R2 0.60** (naive RMSE 1.92 °C). Best single model: LightGBM (RMSE 0.65 °C) |
| 1-day-ahead temperature forecast | Ensemble RMSE 0.28 °C, R2 0.93 (persistence RMSE 0.30 °C) |
| Precipitation forecast | No skill beyond climatology (R2 about 0) - reported honestly |
| Forward forecast | Issued with data through 2026-10-13 (window 2026-10-14 to 2027-01-11); most of it has already elapsed, so it is labelled as an *issued-in-the-past* forecast |
| Anomalies | Z-score 5.1%, IQR 9.4%, Isolation Forest 1.0% flagged; 2.4% consensus (>= 2 detectors) |
| Air quality | Rain is associated with approximately 25% lower PM2.5 concentrations in 88% of observed locations (an association, not a causal estimate); weather + geography explain R2 0.49 of log-PM2.5 |
| Spatial | Moran's I 0.63 for temperature; 6 climate regimes; each degree of absolute latitude lowers mean temperature by 0.30 °C |

![Temperature: 90-day-ahead forecasts on the held-out last 90 days (gap = excluded corrupted day).](outputs/figures/fc_01_multistep_temperature.png)
<sub>Temperature: 90-day-ahead forecasts on the held-out last 90 days (gap = excluded corrupted day).</sub>


---

## 2. Assessment requirements checklist

| Requirement | Where it is done |
|---|---|
| **Basic** - handle missing values, outliers, normalise | `src/clean.py` (section 3), scaling in `anomaly.py` / `advanced.py` |
| **Basic** - EDA, trends, correlations, temperature & precipitation visualisations | `src/eda.py` -> `outputs/figures/eda_*.png` |
| **Basic** - basic forecasting model + several metrics, using `last_updated` | `src/forecast.py` (MAE, RMSE, MAPE, R2, bias) |
| **Advanced** - anomaly detection and outlier analysis | `src/anomaly.py` (3 detectors + consensus) |
| **Advanced** - multiple forecasting models, compared | `src/forecast.py` (5 models, walk-forward validation) |
| **Advanced** - ensemble of models | `src/forecast.py` (equal-weight and NNLS-stacked ensembles) |
| **Advanced** - climate analysis | `src/advanced.py` (climatology, trends, year-over-year) |
| **Advanced** - environmental impact (air quality vs weather) | `src/advanced.py` |
| **Advanced** - feature importance, several techniques | `src/advanced.py` (gain, permutation, SHAP, mutual information, Spearman) |
| **Advanced** - spatial analysis and geographical patterns | `src/advanced.py` (maps, Moran's I, k-means regimes, country/continent tables) |
| **Deliverable** - PM Accelerator mission displayed | Top of this README, of `REPORT.md` and of `REPORT.html` |
| **Deliverable** - report with all analyses | [REPORT.md](REPORT.md) / [REPORT.html](REPORT.html) |
| **Deliverable** - `README.md`, `requirements.txt`, one-command run | this file, `requirements.txt`, `run_all.py` |
| **Deliverable** - 1-2 minute demo video | outline in `DEMO_SCRIPT.md`; link at the top of this README |

---

## 3. Data and cleaning

Source: Kaggle *Global Weather Repository* (daily snapshot per city; 41 columns). `last_updated` (`dd-mm-yy HH:MM`, local time) is parsed and used as the time axis for all time-series work.

| Problem found in the raw data | Treatment |
|---|---|
| Country labels in several languages (`Inde`, `Südkorea`, `Польша`, `火鸡` ...) and location names reused across countries | Harmonised to English; locations keyed as `country \| location` |
| Impossible values: 79.3 °C, pressure up to 3006 mb, wind up to 2963 kph, `-9999` sentinels, negative PM10 | Physical bounds -> set to missing -> imputed causally |
| Spreadsheet-corrupted location `#NAME?`, duplicates, locations with < 30 rows | Dropped |
| **Corrupted collection day 2026-08-17** (Asian/European temperatures 15-25 °C too cold) | Detected with a causal rule, repaired, and **excluded from scoring** |
| **Snapshot-hour drift** (13.1h -> 8.9h local) creating a fake cooling trend | Diurnal correction `temperature_adj`, fitted on training data only |
| Redundant unit duplicates (°F, mph, in, miles), skewed air-quality columns | Dropped / `log1p` copies; RobustScaler (Isolation Forest) and StandardScaler (k-means) |
| Missing values | None in raw file; the 410 cells created by the steps above are forward-filled within location, then filled with training-period medians |
| Uneven location coverage | The global series uses a stable panel of 182 locations observed on >= 95% of days |

![The snapshot-hour artefact (left), its effect on raw vs corrected temperature (middle) and the estimated diurnal curves (right).](outputs/figures/eda_08_snapshot_hour_artifact.png)
<sub>The snapshot-hour artefact (left), its effect on raw vs corrected temperature (middle) and the estimated diurnal curves (right).</sub>


---

## 4. Forecasting - every model used

**Targets.** Global daily mean over the stable panel of: (1) **temperature** (`temperature_adj`, hour-corrected - primary), (2) **precipitation** (`precip_mm`), and, only for comparison, (3) **raw temperature**.

**Tasks and horizons**

| Task | Horizon | Models | Evaluation |
|---|---|---|---|
| A. Long-range | 90 days ahead, forecast from a fixed origin | Naive, Seasonal-Naive, Harmonic regression, SARIMAX, LightGBM + 2 ensembles | Walk-forward, 3 folds of 90 days; fold 3 (2026-07-16 to 2026-10-13) is the untouched test |
| B. Short-range | 1 day ahead, rolling over the same last 90 days | Persistence, Ridge, LightGBM, SARIMAX + ensemble | One-step-ahead on the test window |
| C. Forward | Next 90 days beyond the data | Equal-weight ensemble of the 4 non-trivial models | Issued with data through 2026-10-13; can be scored later |

**Models**

| Model | What it is | Key settings |
|---|---|---|
| **Naive** | Repeat the last observed value | baseline |
| **Seasonal-Naive** | Value from the same day one year earlier | lag 365 days; baseline |
| **Harmonic regression** | Linear regression on annual Fourier terms | K = 3 sine/cosine pairs (period 365.25 d) |
| **SARIMAX** | Regression with ARMA errors on Fourier terms | order (1,0,1) + constant, Fourier K = 3 (task A/C); order (2,0,1) with one-step updating (task B) |
| **LightGBM** (task A) | Gradient-boosted trees on features available at the forecast origin | Fourier terms, day of year, value 365 days earlier and its 7-day moving average; 300 trees, learning rate 0.03, 8 leaves, subsample 0.8 |
| **Ridge / LightGBM** (task B) | Lag-feature regressions | lags 1, 2, 3, 7, 14 days, 7-day moving average, Fourier terms; Ridge alpha = 1 |
| **Ensemble (equal weight)** | Mean of Seasonal-Naive, Harmonic, SARIMAX and LightGBM (task A); of Ridge, LightGBM and SARIMAX (task B) | no fitted parameters |
| **Ensemble (NNLS stacked)** | Non-negative least-squares weights learned on folds 1-2 only | weights: Harmonic 0.78, SARIMAX 0.22 |

All random seeds are fixed (`SEED = 42`); hyper-parameters were set in advance and **not tuned on the test fold**.

---

## 5. Forecast results

### 5.1 Temperature, 90 days ahead - test fold (2026-07-16 to 2026-10-13)

| model | MAE | RMSE | MAPE_% | R2 | Bias |
|---|---|---|---|---|---|
| Naive | 1.607 | 1.922 | 6.918 | -2.236 | 1.598 |
| SeasonalNaive | 0.634 | 0.756 | 2.638 | 0.499 | 0.493 |
| Harmonic | 0.756 | 0.843 | 3.170 | 0.377 | 0.753 |
| SARIMAX | 0.734 | 0.822 | 3.080 | 0.408 | 0.730 |
| LightGBM | 0.531 | 0.652 | 2.223 | 0.627 | 0.160 |
| Ensemble_Avg | 0.570 | 0.679 | 2.371 | 0.596 | 0.534 |
| Ensemble_Stacked | 0.751 | 0.838 | 3.150 | 0.384 | 0.748 |

*MAPE in %, bias = mean(forecast - actual) in °C.* Scoring uses only days whose target was actually observed (the corrupted day is excluded).

### 5.2 RMSE across all three walk-forward folds

| model | fold 1 | fold 2 | fold 3 (test) | mean |
|---|---|---|---|---|
| Naive | 2.697 | 2.626 | 1.922 | 2.415 |
| SeasonalNaive | 1.117 | 0.914 | 0.756 | 0.929 |
| Harmonic | 0.888 | 0.924 | 0.843 | 0.885 |
| SARIMAX | 0.867 | 0.895 | 0.822 | 0.861 |
| LightGBM | 1.480 | 0.718 | 0.652 | 0.950 |
| Ensemble_Avg | 1.035 | 0.809 | 0.679 | 0.841 |
| Ensemble_Stacked | 0.883 | 0.917 | 0.838 | 0.880 |

Fold winners among the non-trivial models: fold 1: SARIMAX, fold 2: LightGBM, fold 3: LightGBM. The equal-weight ensemble has the lowest *average* RMSE across folds (0.841) and wins 0 of 3 individual folds. Model rankings flip between folds, so the ensemble is best read as a robust hedge rather than the winner of any single window.
![RMSE per fold and model (fold 3 = test).](outputs/figures/fc_03_rmse_by_fold.png)
<sub>RMSE per fold and model (fold 3 = test).</sub>


### 5.3 Temperature, 1 day ahead (same last 90 days)

| model | MAE | RMSE | MAPE_% | R2 | Bias |
|---|---|---|---|---|---|
| Persistence | 0.229 | 0.300 | 0.952 | 0.921 | 0.038 |
| Ridge | 0.227 | 0.292 | 0.941 | 0.925 | 0.069 |
| LightGBM | 0.237 | 0.295 | 0.984 | 0.924 | 0.024 |
| SARIMAX | 0.229 | 0.292 | 0.950 | 0.926 | 0.076 |
| Ensemble_Avg | 0.225 | 0.285 | 0.935 | 0.929 | 0.056 |
![One-day-ahead forecasts on the last 90 days.](outputs/figures/fc_02_onestep_temperature.png)
<sub>One-day-ahead forecasts on the last 90 days.</sub>


### 5.4 Precipitation

| model | MAE | RMSE | R2 |
|---|---|---|---|
| Naive | 0.045 | 0.074 | -0.101 |
| SeasonalNaive | 0.062 | 0.087 | -0.527 |
| Harmonic | 0.053 | 0.073 | -0.061 |
| SARIMAX | 0.053 | 0.072 | -0.053 |
| LightGBM | 0.052 | 0.073 | -0.064 |
| Ensemble_Avg | 0.052 | 0.073 | -0.075 |
| Ensemble_Stacked | 0.052 | 0.073 | -0.063 |

| model | MAE | RMSE | R2 |
|---|---|---|---|
| Persistence | 0.062 | 0.093 | -0.719 |
| Ridge | 0.051 | 0.072 | -0.027 |
| LightGBM | 0.048 | 0.071 | -0.013 |
| SARIMAX | 0.049 | 0.071 | -0.010 |
| Ensemble_Avg | 0.049 | 0.071 | 0.001 |

Global mean precipitation is intermittent and noisy: **no model beats climatology** (R2 about 0 or negative), so no skill is claimed. ![Precipitation: 90-day-ahead forecasts on the held-out last 90 days.](outputs/figures/fc_01_multistep_precipitation.png)
<sub>Precipitation: 90-day-ahead forecasts on the held-out last 90 days.</sub>


### 5.5 Why the diurnal correction matters (90-day RMSE, raw vs corrected temperature)

| model | RMSE raw temperature | RMSE corrected temperature |
|---|---|---|
| Naive | 1.991 | 1.922 |
| SeasonalNaive | 1.725 | 0.756 |
| Harmonic | 2.554 | 0.843 |
| SARIMAX | 1.847 | 0.822 |
| LightGBM | 0.733 | 0.652 |
| Ensemble_Avg | 1.563 | 0.679 |
| Ensemble_Stacked | 2.553 | 0.838 |

### 5.6 Reading the results honestly

* All seasonal-structure models **over-predict** on the test window (ensemble bias +0.53 °C), consistent with the residual drift (-0.56 °C/yr) that a leak-free correction cannot remove.
* **NNLS stacking did not help** (test RMSE 0.84 vs 0.68 for equal weights), so equal weights are used for the forward forecast.
* One-day-ahead gains over persistence are modest (5% lower RMSE) because the global mean is highly autocorrelated.
* Forecasts are for the **global (panel) mean**; city-level forecasting is future work.

---

## 6. Forward forecast

Issued **with data through 2026-10-13**: temperature falls from 22.1 °C on 2026-10-14 to 15.9 °C on 2027-01-11 (northern-hemisphere winter dominates the panel); precipitation stays near 0.12 mm/day. The 80% band comes from SARIMAX. Table: `outputs/tables/future_forecast_90d.csv` (a dated copy is kept in `outputs/tables/archive/`).

![Forecast issued with data through 2026-10-13.](outputs/figures/fc_05_future_forecast.png)
<sub>Forecast issued with data through 2026-10-13.</sub>


Most of this window has already elapsed, so treat it as a *pseudo-prospective* forecast. To score it for real: download a newer Kaggle snapshot into `data/raw/`, re-run `clean.py` and `eda.py`, then run `python src/score_saved_forecast.py` - it scores only days after 2026-10-13. Re-running the full pipeline on newer data produces a new forecast from the new end date.

---

## 7. Other analyses

* **Anomaly detection** (`anomaly.py`): deviations from each location's own rolling normal; Z-score (MAD), 3xIQR fences and Isolation Forest, plus a >= 2-detector consensus (2.43% of observations). The detectors agree only weakly (Jaccard 0.08-0.15). Anomalies concentrate in heavy-rain, gusty, pressure-drop events.
![Flag rate per detector and pairwise agreement.](outputs/figures/anom_01_detectors.png)
<sub>Flag rate per detector and pairwise agreement.</sub>

* **Climate analysis**: monthly climatology by continent, regional descriptors and year-over-year change. The record is only 2.4 years, so the fitted trend (global -0.45 °C/yr) is read as **residual measurement drift, not climate change**.
* **Environmental impact**: within-city correlations show wind dilutes NO2 (r = -0.31), ozone follows UV and temperature, and rain coincides with cleaner air (an association). Median PM2.5 by continent (µg/m³): Africa 15.5, Asia 22.6, Europe 10.6, North America 9.5, Oceania 5.6, South America 9.2.
![Air quality vs weather: pooled and within-city Spearman correlations.](outputs/figures/aq_01_correlations.png)
<sub>Air quality vs weather: pooled and within-city Spearman correlations.</sub>

* **Feature importance** (5 techniques: LightGBM gain, permutation, SHAP, mutual information, |Spearman|). Next-day temperature *change* (R2 0.18): top features temp, d_temp_24h, latitude, humidity. Log-PM2.5 from weather and geography only (R2 0.49): top features longitude, latitude, temp, cloud.
![Feature importance by technique - next-day temperature change.](outputs/figures/fi_next_day_temp_change_techniques.png)
<sub>Feature importance by technique - next-day temperature change.</sub>

* **Spatial analysis**: maps, Moran's I (temperature 0.63, humidity 0.69, PM2.5 0.30), 6 k-means climate regimes, and country/continent tables.
![Mean temperature, share of rainy observations and median PM2.5 per location.](outputs/figures/spatial_01_maps.png)
<sub>Mean temperature, share of rainy observations and median PM2.5 per location.</sub>


---

## 8. Leakage controls

* The diurnal correction is estimated **only from data before 2026-01-16** (the start of the first evaluation window) and then applied to all rows.
* **Imputation is causal:** forward-fill within location, then training-period medians - no interpolation from the future.
* **The corrupted-day detector is causal:** trailing 7-observation reference and a threshold calibrated on training dates only; it flags exactly one day (2026-08-17).
* Days that were repaired or under-covered are **excluded from scoring**.
* Ensemble weights come from folds 1-2 only; hyper-parameters were not tuned on the test fold; the feature-importance split uses the same cutoff.
* *Remaining caveats:* stable-panel membership and dropping locations with < 30 observations use counts over the whole record (not values); the anomaly analysis is descriptive and uses a centred window by design; equal weights for the forward forecast were chosen after seeing that stacking underperformed.

---

## 9. Repository layout and how to run

```
run_all.py                one command: runs every stage below
requirements.txt
README.md                 this file (generated by src/build_readme.py)
REPORT.md / REPORT.html   full report with all figures and tables
DEMO_SCRIPT.md            outline for the 1-2 minute demo video
src/
  clean.py                1. cleaning, causal imputation, artefact correction
  eda.py                  2. exploratory data analysis
  anomaly.py              3. anomaly detection
  forecast.py             4. forecasting (A, B, C), metrics, figures
  advanced.py             5. climate, air quality, feature importance, spatial
  build_report.py         6. REPORT.md        export_html.py -> REPORT.html
  build_readme.py         7. README.md
  score_saved_forecast.py optional: score the archived forecast on newer data
data/raw/                 put GlobalWeatherRepository.csv here (not committed)
data/processed/           cleaned data + meta.json (generated)
outputs/figures/          36 PNG figures
outputs/tables/           every metric quoted above (CSV); archive/ = dated forward forecasts
assets/                   world outlines (GeoJSON) for the maps
```

```bash
pip install -r requirements.txt
# download "Global Weather Repository" from Kaggle (nelgiriyewithana/global-weather-repository)
# and place GlobalWeatherRepository.csv in data/raw/
python run_all.py
```
Python 3.10+, single CPU core, no GPU. Run stages individually from `src/` if you prefer. **Windows:** use a regular Python install (not an embedded one such as LibreOffice's), and if you see a `UnicodeEncodeError` set `$env:PYTHONUTF8="1"` (PowerShell) first. Outputs may differ from the numbers above in the last decimals depending on package versions.

---

## 10. Limitations and next steps

* **Short record (2.4 years):** no climate-trend inference; each season is seen at most twice, which limits long-horizon accuracy.
* **One snapshot per day per city at a drifting local hour:** the correction is model-based and leaves about -0.56 °C/yr of residual drift; a fixed-hour collection protocol would fix this at the source.
* **Mostly one (capital) city per country:** country results are city results.
* **Aggregate target:** the next step is city-level panel forecasting (LightGBM / temporal fusion models), probabilistic intervals with conformal prediction, and exogenous drivers (e.g. ENSO, reanalysis data).
* **Anomaly detectors disagree:** thresholds were not tuned against labelled events and should be reviewed with domain experts.
