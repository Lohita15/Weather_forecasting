"""Step 3 (advanced) - Anomaly detection & outlier analysis.

Anomalies are measured against each location's own local normal: value minus a centred 15-day rolling
median, so seasonality and climate differences between places don't masquerade as outliers.
Three detectors are compared: modified Z-score, IQR fences, Isolation Forest (+ consensus of >=2).
"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from common import CLEAN, TAB, savefig, draw_world, SEED

df = pd.read_parquet(CLEAN).sort_values(["location_id", "last_updated"]).reset_index(drop=True)
df["precip_log"] = np.log1p(df["precip_mm"])
base = {"temperature_celsius": "d_temp", "pressure_mb": "d_pressure", "humidity": "d_humidity",
        "wind_kph": "d_wind", "precip_log": "d_precip", "cloud": "d_cloud"}
g = df.groupby("location_id")
for c, n in base.items():
    med = g[c].transform(lambda s: s.rolling(15, center=True, min_periods=5).median())
    df[n] = df[c] - med
dev = list(base.values())
df[dev] = df[dev].fillna(0)

# --- detector 1: modified z-score (MAD) on temperature deviation, per location --------------
def mod_z(s):
    mad = np.median(np.abs(s - np.median(s)))
    return 0.6745 * (s - np.median(s)) / (mad if mad > 0 else 1e-9)
z = df.groupby("location_id")[dev].transform(mod_z)
df["flag_z"] = (z[["d_temp", "d_pressure", "d_humidity", "d_wind"]].abs() > 4.5).any(axis=1)

# --- detector 2: IQR fences on the pooled deviations (1.5 x IQR is too loose here; use 3 x IQR) --
q1, q3 = df[dev].quantile(.25), df[dev].quantile(.75)
iqr = q3 - q1
df["flag_iqr"] = ((df[dev] < q1 - 3 * iqr) | (df[dev] > q3 + 3 * iqr))[["d_temp", "d_pressure", "d_humidity", "d_wind"]].any(axis=1)

# --- detector 3: Isolation Forest on all scaled deviations ---------------------------------
X = RobustScaler().fit_transform(df[dev])
iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED, n_jobs=-1).fit(X)
df["iso_score"] = -iso.score_samples(X)
df["flag_iso"] = iso.predict(X) == -1

df["n_flags"] = df[["flag_z", "flag_iqr", "flag_iso"]].sum(axis=1)
df["consensus"] = df["n_flags"] >= 2
rates = df[["flag_z", "flag_iqr", "flag_iso", "consensus"]].mean().mul(100).round(2)
print("anomaly rate (%):\n", rates.to_string())

# overlap matrix (Jaccard)
names = ["flag_z", "flag_iqr", "flag_iso"]
jac = pd.DataFrame({a: {b: (df[a] & df[b]).sum() / max((df[a] | df[b]).sum(), 1) for b in names} for a in names})
jac.round(3).to_csv(TAB / "anomaly_detector_overlap.csv")

# ---- outputs -------------------------------------------------------------------------------
# by continent / country
cont = df.groupby("continent")["consensus"].agg(["mean", "sum"]).mul([100, 1]).round(2).sort_values("mean", ascending=False)
cont.columns = ["anomaly_rate_pct", "n_anomalies"]; cont.to_csv(TAB / "anomaly_by_continent.csv")
ctry = df.groupby("country")["consensus"].agg(["mean", "sum", "size"])
ctry = ctry[ctry["size"] >= 500].sort_values("mean", ascending=False)
ctry["mean"] *= 100; ctry.rename(columns={"mean": "anomaly_rate_pct", "sum": "n_anomalies", "size": "n_obs"}).round(2).to_csv(TAB / "anomaly_by_country.csv")
top = df[df["consensus"]].assign(abs_dt=lambda x: x["d_temp"].abs()).sort_values("iso_score", ascending=False).head(15)
top[["country", "location_name", "last_updated", "temperature_celsius", "d_temp", "d_pressure", "d_wind", "precip_mm", "condition_text", "iso_score"]].round(2).to_csv(TAB / "top_anomalies.csv", index=False)
mon = df.groupby(df["last_updated"].dt.to_period("M").dt.to_timestamp())["consensus"].mean().mul(100)

# fig 1: detector overlap + rates
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
rates.plot.bar(ax=ax[0], color=["C0", "C1", "C2", "C3"]); ax[0].set_ylabel("% of observations flagged"); ax[0].set_title("Anomaly rate by detector"); ax[0].tick_params(axis="x", rotation=0)
sns.heatmap(jac, annot=True, fmt=".2f", cmap="Blues", ax=ax[1]); ax[1].set_title("Detector agreement (Jaccard)")
savefig("anom_01_detectors")

# fig 2: example location with flagged points
ex = df[df["country"].isin(["United States of America", "India", "Russia"])].groupby("location_id")["consensus"].sum().idxmax()
e = df[df["location_id"] == ex]
plt.figure(figsize=(12, 4)); plt.plot(e["last_updated"], e["temperature_celsius"], lw=.8, color="grey")
f = e[e["consensus"]]; plt.scatter(f["last_updated"], f["temperature_celsius"], color="red", s=30, zorder=3, label="consensus anomaly")
plt.title(f"Detected anomalies - {ex}"); plt.ylabel("°C"); plt.legend(); savefig("anom_02_example_location")

# fig 3: what drives anomalies - deviation distributions normal vs anomalous
norm_s = df[~df["consensus"]].sample(8000, random_state=SEED); anom_s = df[df["consensus"]]   # KDE on 170k points is very slow
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
for a, c in zip(ax, ["d_temp", "d_pressure", "d_humidity", "d_wind"]):
    sns.kdeplot(norm_s[c], ax=a, label="normal", fill=True); sns.kdeplot(anom_s[c], ax=a, label="anomaly", fill=True, color="red")
    a.set_title(c); a.set_xlim(df[c].quantile(.001), df[c].quantile(.999))
ax[0].legend(); savefig("anom_03_deviation_distributions")

# fig 4: map of anomaly rate per location + monthly trend
loc = df.groupby("location_id").agg(lat=("latitude", "first"), lon=("longitude", "first"), r=("consensus", "mean"))
fig, ax = plt.subplots(figsize=(12, 5.5)); draw_world(ax)
s = ax.scatter(loc["lon"], loc["lat"], c=loc["r"] * 100, cmap="Reds", s=28, edgecolor="k", linewidth=.2, vmax=loc["r"].quantile(.95) * 100)
plt.colorbar(s, label="% anomalous observations", shrink=.7); ax.set_title("Where do anomalies concentrate?"); savefig("anom_04_map")
plt.figure(figsize=(10, 3.5)); mon.plot(marker="o"); plt.ylabel("% consensus anomalies"); plt.title("Anomaly rate by month"); savefig("anom_05_monthly")

# condition analysis
cond = df.groupby("condition_text")["consensus"].agg(["mean", "size"])
cond = cond[cond["size"] >= 1000].sort_values("mean", ascending=False).head(8)
cond["mean"] = (cond["mean"] * 100).round(2); cond.rename(columns={"mean": "anomaly_rate_pct", "size": "n_obs"}).to_csv(TAB / "anomaly_by_condition.csv")
df[["location_id", "last_updated", "iso_score", "n_flags", "consensus"]].to_parquet(TAB / "anomaly_flags.parquet", index=False)
print(cont.head(6).to_string()); print(cond.head(5).to_string()); print(jac.round(2).to_string())
print(top[["country", "location_name", "last_updated", "temperature_celsius", "d_temp"]].head(5).to_string())
