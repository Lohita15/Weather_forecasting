# 1-2 minute demo video - suggested script

Record your screen (Loom, OBS, Zoom or QuickTime), upload to YouTube/Drive/Vimeo and paste the link in the submission form.

| Time | Show | Say |
|---|---|---|
| 0:00-0:10 | `README.md` top, with the PM Accelerator mission banner | "Weather trend forecasting on the Global Weather Repository - advanced track. Mission shown at the top of the report." |
| 0:10-0:30 | `src/clean.py` + `outputs/tables/cleaning_log.csv` + `outputs/figures/eda_08_snapshot_hour_artifact.png` | "Cleaning found mixed-language countries, impossible values, a corrupted day and a drift in snapshot hour that fakes a 2 °C cooling; I corrected it." |
| 0:30-0:50 | `outputs/figures/anom_01_detectors.png`, `eda_01_global_time_series.png` | "EDA plus three anomaly detectors that I compare - they agree only weakly." |
| 0:50-1:20 | `src/forecast.py` (walk-forward folds) + `fc_01_multistep_temperature.png` + metrics table in the report | "Five models and an ensemble, evaluated leak-free on the last 90 days: ensemble RMSE 0.68 °C, R2 0.59. The diurnal correction is fitted on earlier data only. Precipitation has no skill beyond climatology." |
| 1:20-1:50 | `aq_01_correlations.png`, `fi_next_day_temp_change_techniques.png`, `spatial_01_maps.png` | "Air quality vs weather, five feature-importance techniques, and spatial analysis with Moran's I and climate regimes." |
| 1:50-2:00 | Terminal: `python run_all.py` | "Everything reproduces with one command." |
