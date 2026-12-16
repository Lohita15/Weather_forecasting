"""Step 1 - Data cleaning & preprocessing.

Input : data/raw/GlobalWeatherRepository.csv
Output: data/processed/weather_clean.parquet, outputs/tables/cleaning_log.csv
"""
import numpy as np, pandas as pd
from common import RAW, CLEAN, TAB
from countries import standardise, continent

log = []
def note(step, detail, n=None):
    log.append({"step": step, "detail": detail, "rows_or_cells": n})
    print(f"[clean] {step}: {detail}" + (f" ({n:,})" if n is not None else ""))

df = pd.read_csv(RAW)
note("load", f"raw shape {df.shape[0]:,} x {df.shape[1]}", df.shape[0])
note("missing", "null values in raw file", int(df.isna().sum().sum()))

# ---- 1. parse time (dd-mm-yy HH:MM, local time of the location) ------------------------
df["last_updated"] = pd.to_datetime(df["last_updated"], format="%d-%m-%y %H:%M")
df["date"] = df["last_updated"].dt.normalize()

# ---- 2. standardise country labels (file mixes English/French/German/Russian/Chinese...) --
df["country_raw"] = df["country"]
df["country"] = df["country"].map(standardise)
note("country_labels", "non-English / inconsistent country labels harmonised",
     int((df["country"] != df["country_raw"]).sum()))
df["continent"] = df["country"].map(continent)
note("continent", "continent derived from country; unmapped rows", int((df["continent"] == "Unknown").sum()))

# ---- 3. location key, corrupted names, duplicates ---------------------------------------
bad = df["location_name"].str.startswith("#")
note("corrupt_names", "rows with spreadsheet-corrupted location name (#NAME?) dropped", int(bad.sum()))
df = df[~bad].copy()
df["location_id"] = df["country"] + " | " + df["location_name"]
d = df.duplicated(["location_id", "last_updated"]).sum()
df = df.drop_duplicates(["location_id", "last_updated"])
note("duplicates", "duplicate (location, timestamp) rows dropped", int(d))
cnt = df["location_id"].value_counts()
sparse = cnt[cnt < 30].index
note("sparse_locations", f"locations with <30 observations dropped ({len(sparse)} locations)",
     int(df["location_id"].isin(sparse).sum()))
df = df[~df["location_id"].isin(sparse)].copy()

# ---- 4. drop redundant unit-duplicate columns ------------------------------------------
redundant = ["temperature_fahrenheit", "feels_like_fahrenheit", "wind_mph", "gust_mph",
             "pressure_in", "precip_in", "visibility_miles", "last_updated_epoch",
             "sunrise", "sunset", "moonrise", "moonset", "timezone", "country_raw"]
df = df.drop(columns=redundant)
note("redundant_columns", f"dropped {len(redundant)} redundant/unit-duplicate columns")

# ---- 5. physically impossible values -> NaN (then imputed) ------------------------------
rules = {
    "temperature_celsius": (-90, 60), "feels_like_celsius": (-90, 70),
    "pressure_mb": (850, 1090), "wind_kph": (0, 250), "gust_kph": (0, 350),
    "humidity": (0, 100), "cloud": (0, 100), "visibility_km": (0, 100), "uv_index": (0, 20),
    "precip_mm": (0, 500),
}
for c, (lo, hi) in rules.items():
    m = (df[c] < lo) | (df[c] > hi)
    if m.sum():
        df.loc[m, c] = np.nan
        note("impossible_value", f"{c} outside [{lo},{hi}] set to NaN", int(m.sum()))
aq = [c for c in df.columns if c.startswith("air_quality_") and "index" not in c]
for c in aq:
    m = df[c] < 0   # -9999 sentinels and negative concentrations
    if m.sum():
        df.loc[m, c] = np.nan
        note("sentinel", f"{c} negative / -9999 sentinel set to NaN", int(m.sum()))


# ---- 5b. corrupted collection days (CAUSAL detector) ---------------------------------------
# On 2026-08-17 hundreds of locations report temperatures 15-25 degC below the neighbouring days (e.g. Baghdad in
# August at about -22 degC), which is impossible. Detection uses only PAST information:
#   * each location's reference is the median of its previous 7 observations (trailing window, no future values);
#   * the day statistic is the cross-location mean deviation from that reference;
#   * the outlier threshold (median/MAD of the day statistic) is estimated on TRAINING dates only (< FIT_CUTOFF).
FIT_CUTOFF = df["date"].max() - pd.Timedelta(days=270)     # start of the first walk-forward evaluation window
df = df.sort_values(["location_id", "last_updated"]).reset_index(drop=True)
_trail = df.groupby("location_id")["temperature_celsius"].transform(lambda s: s.shift(1).rolling(7, min_periods=3).median())
_day = (df["temperature_celsius"] - _trail).groupby(df["date"]).mean()
_cnt = df.groupby("date").size()
_tr = _day.index < FIT_CUTOFF
_ref = _day[_tr].dropna()          # first days have no past window -> NaN, ignore them
_med = _ref.median(); _mad = 1.4826 * np.median(np.abs(_ref - _med))
bad_days = _day.index[(np.abs(_day - _med) > 8 * _mad) & (np.abs(_day) > 2.0) & (_cnt.reindex(_day.index) >= 50)]
df["temp_imputed"] = False
for d in bad_days:
    m = df["date"] == d
    df.loc[m, "temp_imputed"] = True
    df.loc[m, ["temperature_celsius", "feels_like_celsius"]] = np.nan
    note("corrupted_day", f"{d.date()}: cross-location mean deviation from trailing median {_day[d]:+.1f} degC (threshold from training dates only); temperature fields reset to NaN and re-imputed causally", int(m.sum()))
note("corrupted_day_detector", f"causal detector (trailing 7-obs median, threshold from dates < {FIT_CUTOFF.date()}): {len(bad_days)} day(s) flagged")

# ---- 6. imputation (CAUSAL) -----------------------------------------------------------------
# 1) forward-fill within each location (limit 5) - uses PAST observations only, never future ones;
# 2) anything still missing gets the location median computed on TRAINING rows only (< FIT_CUTOFF);
# 3) last resort: the training-period global median of that column.
# Evaluation-period values therefore never influence any filled value.
df = df.sort_values(["location_id", "last_updated"]).reset_index(drop=True)
num = df.select_dtypes("number").columns.difference(["latitude", "longitude"])
n_missing = int(df[num].isna().sum().sum())
train_rows = df["date"] < FIT_CUTOFF
df[num] = df.groupby("location_id")[num].transform(lambda s: s.ffill(limit=5))
loc_med = df.loc[train_rows].groupby("location_id")[num].median()
df[num] = df[num].fillna(df[["location_id"]].join(loc_med, on="location_id")[num])
df[num] = df[num].fillna(df.loc[train_rows, num].median())
note("imputation", f"missing cells forward-filled within location (limit 5), then training-period location median, then training-period global median; remaining NaN: {int(df[num].isna().sum().sum())}", n_missing)

# ---- 7. feature engineering --------------------------------------------------------------
df["year"] = df["last_updated"].dt.year
df["month"] = df["last_updated"].dt.month
df["doy"] = df["last_updated"].dt.dayofyear
df["hour"] = df["last_updated"].dt.hour
df["hemisphere"] = np.where(df["latitude"] >= 0, "Northern", "Southern")
df["lat_band"] = pd.cut(df["latitude"].abs(), [-1, 23.5, 45, 66.5, 91],
                        labels=["Tropical (<23.5)", "Subtropical (23.5-45)", "Temperate (45-66.5)", "Polar (>66.5)"]).astype(str)
# season is hemisphere-aware (meteorological seasons)
n_season = df["month"].map({12:"Winter",1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",
                            6:"Summer",7:"Summer",8:"Summer",9:"Autumn",10:"Autumn",11:"Autumn"})
flip = {"Winter":"Summer","Summer":"Winter","Spring":"Autumn","Autumn":"Spring"}
df["season"] = np.where(df["hemisphere"] == "Northern", n_season, n_season.map(flip))
for c in aq:   # right-skewed -> log1p copies for modelling / correlation
    df[c + "_log1p"] = np.log1p(df[c])
note("features", "added date parts, hemisphere, latitude band, hemisphere-aware season, log1p of skewed air-quality columns")


# ---- 8. snapshot-time (diurnal) correction -------------------------------------------------
# The mean LOCAL hour of the snapshots drifts from ~14:30 (2024) to ~08:20 (2026), because the scraper's
# schedule moved. Mornings are cooler, so raw temperature shows a spurious ~2 degC/yr "cooling".
# We estimate a diurnal curve D(h) per latitude band from within-location residuals (after removing each
# location's own seasonal cycle) and remove it:  temperature_adj = temperature - (D(h) - mean D).
df["snapshot_hour"] = df["last_updated"].dt.hour + df["last_updated"].dt.minute / 60

def _fourier(x, k, period):
    return np.column_stack([f(2 * np.pi * i * x / period) for i in range(1, k + 1) for f in (np.sin, np.cos)])

S = _fourier(df["doy"].to_numpy(), 2, 365.25)
Hh = _fourier(df["snapshot_hour"].to_numpy(), 2, 24)
Xh = np.column_stack([np.ones(len(df)), Hh])
y_all = df["temperature_celsius"].to_numpy()

# --- LEAKAGE CONTROL ------------------------------------------------------------------------
# The correction is *estimated* only from observations before FIT_CUTOFF = start of the first
# walk-forward evaluation window (last 270 days of the record are never used to fit it), excluding
# imputed rows. The learned hour-curve D(h) is then *applied* to every row.
fit_mask = ((df["date"] < FIT_CUTOFF) & ~df["temp_imputed"]).to_numpy()
note("leakage_control", f"diurnal correction fitted only on rows before {FIT_CUTOFF.date()} ({fit_mask.sum():,} rows); applied to all rows", int(fit_mask.sum()))
import json
(CLEAN.parent / "meta.json").write_text(json.dumps({"fit_cutoff": str(FIT_CUTOFF.date()), "last_date": str(df["date"].max().date())}))

loc_ix = {k: v[fit_mask[v]] for k, v in df.groupby("location_id").indices.items()}
band_ix_fit = {k: v[fit_mask[v]] for k, v in df.groupby("lat_band").indices.items()}
band_ix_all = df.groupby("lat_band").indices
D = np.zeros(len(df)); coefs = {}
for it in range(8):          # backfitting = joint least squares of [location seasonality + diurnal curve] on TRAIN rows
    resid = np.zeros(len(df))
    for _, ix in loc_ix.items():
        if len(ix) < 20: continue
        X = np.column_stack([np.ones(len(ix)), S[ix]]); y = y_all[ix] - D[ix]
        resid[ix] = y_all[ix] - D[ix] - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    for band, ix in band_ix_fit.items():
        b = np.linalg.lstsq(Xh[ix], resid[ix] + D[ix], rcond=None)[0]
        coefs[band] = b; D[ix] = Xh[ix] @ b
adj = np.zeros(len(df)); curves = []
for band, ix_all in band_ix_all.items():
    D[ix_all] = Xh[ix_all] @ coefs[band]               # apply learned curve to ALL rows (train, validation, test)
    centre = D[band_ix_fit[band]].mean()               # centring constant from training rows only
    adj[ix_all] = D[ix_all] - centre
    grid = np.arange(0, 24, 1.0); Dg = np.column_stack([np.ones(24), _fourier(grid, 2, 24)]) @ coefs[band]
    curves.append(pd.DataFrame({"lat_band": band, "hour": grid, "diurnal_effect_c": Dg - centre}))
df["temperature_adj"] = df["temperature_celsius"] - adj
pd.concat(curves).round(3).to_csv(TAB / "diurnal_curves.csv", index=False)
note("diurnal_correction", "temperature_adj = temperature minus estimated diurnal effect of snapshot hour (per latitude band); "
     f"mean |adjustment| = {np.abs(adj).mean():.2f} degC")

df.to_parquet(CLEAN, index=False)
note("save", f"clean shape {df.shape[0]:,} x {df.shape[1]}; {df['location_id'].nunique()} locations, {df['country'].nunique()} countries", df.shape[0])
pd.DataFrame(log).to_csv(TAB / "cleaning_log.csv", index=False)
