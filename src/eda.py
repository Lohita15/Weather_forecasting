"""Step 2 - Exploratory data analysis (temperature, precipitation, correlations, patterns)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from common import CLEAN, TAB, savefig, daily_series

df = pd.read_parquet(CLEAN)
daily, n_panel = daily_series(df)
daily = daily.rename(columns={"temperature_celsius": "temp", "precip_mm": "precip", "temperature_adj": "temp_adj"})
daily.to_csv(TAB / "daily_global_series.csv")

# 1 - global temperature & precipitation through time
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(daily.index, daily["temp"], lw=.7, alpha=.6, label="daily mean")
ax[0].plot(daily.index, daily["temp"].rolling(30, center=True).mean(), lw=2, color="C3", label="raw, 30-day mean")
ax[0].plot(daily.index, daily["temp_adj"].rolling(30, center=True).mean(), lw=2, color="C2", label="snapshot-hour corrected, 30-day mean")
ax[0].set_ylabel("Temperature (°C)"); ax[0].set_title("Mean temperature across all locations"); ax[0].legend()
ax[1].plot(daily.index, daily["precip"], lw=.7, alpha=.6, color="C2")
ax[1].plot(daily.index, daily["precip"].rolling(30, center=True).mean(), lw=2, color="C0")
ax[1].set_ylabel("Precipitation (mm)"); ax[1].set_title("Mean precipitation across all locations")
savefig("eda_01_global_time_series")

# 2 - hemisphere seasonality (the global mean hides opposite seasons)
m = df.groupby([df["last_updated"].dt.to_period("M").dt.to_timestamp(), "hemisphere"])["temperature_celsius"].mean().unstack()
ax = m.plot(figsize=(11, 4.5), marker="o", ms=3); ax.set_title("Monthly mean temperature by hemisphere")
ax.set_ylabel("°C"); ax.set_xlabel(""); savefig("eda_02_hemisphere_seasonality")

# 3 - distributions before/after skew handling
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
sns.histplot(df["temperature_celsius"], bins=60, ax=ax[0], color="C3"); ax[0].set_title("Temperature (°C)")
sns.histplot(df["precip_mm"], bins=60, ax=ax[1]); ax[1].set_yscale("log"); ax[1].set_title("Precipitation (mm, log-count)")
sns.histplot(df["air_quality_PM2.5_log1p"], bins=60, ax=ax[2], color="C4"); ax[2].set_title("log1p(PM2.5)")
savefig("eda_03_distributions")

# 4 - correlation heat-map
cols = ["temperature_celsius", "feels_like_celsius", "humidity", "cloud", "precip_mm", "pressure_mb",
        "wind_kph", "gust_kph", "visibility_km", "uv_index", "latitude", "air_quality_PM2.5_log1p",
        "air_quality_Ozone", "moon_illumination"]
corr = df[cols].corr(method="spearman")
plt.figure(figsize=(10, 8)); sns.heatmap(corr, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, cbar_kws={"shrink": .8})
plt.title("Spearman correlation matrix"); savefig("eda_04_correlation")
corr.to_csv(TAB / "correlation_matrix.csv")

# 5 - temperature vs. latitude, by month; precipitation by climate band
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
loc = df.groupby("location_id").agg(lat=("latitude", "first"), temp=("temperature_celsius", "mean"), precip=("precip_mm", "mean"), cont=("continent", "first"))
sns.scatterplot(data=loc, x="lat", y="temp", hue="cont", ax=ax[0], s=40)
ax[0].set_title("Mean temperature vs. latitude (one dot per location)"); ax[0].set_xlabel("Latitude"); ax[0].set_ylabel("°C")
order = ["Tropical (<23.5)", "Subtropical (23.5-45)", "Temperate (45-66.5)", "Polar (>66.5)"]
sns.barplot(data=df, x="lat_band", y="precip_mm", order=order, ax=ax[1], errorbar=None, color="C0")
ax[1].set_title("Mean precipitation by latitude band"); ax[1].set_xlabel(""); ax[1].tick_params(axis="x", rotation=15)
savefig("eda_05_latitude_effects")

# 6 - condition frequencies and rain probability
cond = df["condition_text"].value_counts().head(12)
plt.figure(figsize=(9, 4.5)); sns.barplot(x=cond.values, y=cond.index, color="C0")
plt.title("Most frequent weather conditions"); plt.xlabel("Observations"); savefig("eda_06_conditions")

# 7 - hour of observation / diurnal cycle (local time)
h = df.groupby("hour")["temperature_celsius"].mean()
plt.figure(figsize=(8, 3.6)); h.plot(marker="o"); plt.title("Mean temperature by local hour of snapshot"); plt.xlabel("Hour"); plt.ylabel("°C")
savefig("eda_07_hour_effect")

# summary tables
summ = df[["temperature_celsius", "precip_mm", "humidity", "pressure_mb", "wind_kph", "air_quality_PM2.5"]].describe().T
summ.to_csv(TAB / "summary_stats.csv")
wet = (df["precip_mm"] > 0.1).mean()
stats = {
    "n_rows": len(df), "n_locations": df["location_id"].nunique(), "n_countries": df["country"].nunique(),
    "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
    "global_mean_temp": round(df["temperature_celsius"].mean(), 2), "share_wet_obs": round(wet, 4),
    "corr_temp_feels": round(corr.loc["temperature_celsius", "feels_like_celsius"], 3),
    "corr_temp_humidity": round(corr.loc["temperature_celsius", "humidity"], 3),
    "corr_temp_lat": round(corr.loc["temperature_celsius", "latitude"], 3),
    "corr_precip_humidity": round(corr.loc["precip_mm", "humidity"], 3),
    "corr_precip_cloud": round(corr.loc["precip_mm", "cloud"], 3),
    "corr_precip_pressure": round(corr.loc["precip_mm", "pressure_mb"], 3),
    "stable_panel_locations": n_panel, "daily_temp_min": round(daily["temp"].min(), 2), "daily_temp_max": round(daily["temp"].max(), 2),
}
pd.Series(stats).to_csv(TAB / "eda_stats.csv", header=["value"])
print(pd.Series(stats).to_string())

# 8 - data-collection artefact: snapshot hour drift and its effect on raw temperature
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
mh = daily["snapshot_hour"].resample("MS").mean(); ax[0].plot(mh.index, mh.values, marker="o", ms=3); ax[0].set_title("Mean local hour of snapshot"); ax[0].set_ylabel("hour")
mm = daily[["temp", "temp_adj"]].resample("MS").mean(); mm.plot(ax=ax[1]); ax[1].set_title("Monthly global mean: raw vs hour-corrected"); ax[1].set_ylabel("°C"); ax[1].legend(["raw", "corrected"])
dc = pd.read_csv(TAB / "diurnal_curves.csv"); sns.lineplot(data=dc, x="hour", y="diurnal_effect_c", hue="lat_band", ax=ax[2]); ax[2].set_title("Estimated diurnal effect (°C)"); ax[2].legend(fontsize=7)
savefig("eda_08_snapshot_hour_artifact")
yoy = daily.assign(m=daily.index.month, y=daily.index.year).groupby(["m", "y"])[["temp", "temp_adj"]].mean().unstack()
pd.Series({"yoy_raw_mean_2025_to_2026": round((yoy["temp"][2026] - yoy["temp"][2025]).mean(), 2),
           "yoy_adj_mean_2025_to_2026": round((yoy["temp_adj"][2026] - yoy["temp_adj"][2025]).mean(), 2),
           "hour_2024": round(daily.loc["2024", "snapshot_hour"].mean(), 2), "hour_2026": round(daily.loc["2026", "snapshot_hour"].mean(), 2)}).to_csv(TAB / "snapshot_artifact_stats.csv", header=["value"])
print(pd.read_csv(TAB / "snapshot_artifact_stats.csv").to_string())
