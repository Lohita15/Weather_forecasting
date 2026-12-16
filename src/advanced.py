"""Step 5 (advanced) - Climate analysis, environmental impact (air quality), feature importance,
spatial analysis and geographic patterns."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_regression
import lightgbm as lgb, shap
import json
from common import CLEAN, TAB, savefig, draw_world, SEED

df = pd.read_parquet(CLEAN)
META = json.loads((CLEAN.parent / "meta.json").read_text())
df["temp"] = df["temperature_adj"]           # snapshot-hour-corrected temperature
df["wet"] = (df["precip_mm"] > 0.1).astype(int)
CONT = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]
out = {}

# =============================== A. CLIMATE ANALYSIS ==========================================
# A1 monthly climatology by continent
clim = df.groupby(["continent", "month"])["temp"].mean().unstack().loc[CONT]
plt.figure(figsize=(10, 3.8)); sns.heatmap(clim, annot=True, fmt=".0f", cmap="RdYlBu_r", cbar_kws={"label": "°C"})
plt.title("Climatology: mean temperature by continent and month"); plt.xlabel("Month"); savefig("clim_01_temperature_climatology")
clim.round(2).to_csv(TAB / "climate_temp_climatology.csv")
pclim = df.groupby(["continent", "month"])["precip_mm"].mean().unstack().loc[CONT]
plt.figure(figsize=(10, 3.8)); sns.heatmap(pclim, annot=True, fmt=".2f", cmap="Blues", cbar_kws={"label": "mm"})
plt.title("Climatology: mean precipitation by continent and month"); plt.xlabel("Month"); savefig("clim_02_precip_climatology")

# A2 regional climate descriptors: seasonal amplitude, wet-day share, wettest month
rows = []
for c in CONT:
    x = df[df.continent == c]; m = x.groupby("month")["temp"].mean(); pm = x.groupby("month")["precip_mm"].mean()
    rows.append({"continent": c, "locations": x["location_id"].nunique(), "mean_temp_C": x["temp"].mean(),
                 "seasonal_amplitude_C": m.max() - m.min(), "mean_precip_mm": x["precip_mm"].mean(),
                 "wet_obs_share_%": x["wet"].mean() * 100, "wettest_month": int(pm.idxmax()),
                 "precip_seasonality_cv": pm.std() / pm.mean()})
reg = pd.DataFrame(rows).round(2); reg.to_csv(TAB / "climate_regional_descriptors.csv", index=False)

# A3 variation over time: deseasonalised monthly anomalies & year-over-year change
df["ym"] = df["last_updated"].dt.to_period("M").dt.to_timestamp()
df["anom"] = df["temp"] - df.groupby(["location_id", "month"])["temp"].transform("mean")
df["anom_p"] = df["precip_mm"] - df.groupby(["location_id", "month"])["precip_mm"].transform("mean")
an = df.groupby(["continent", "ym"])["anom"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(11, 4)); an[CONT].rolling(3, center=True).mean().plot(ax=ax); ax.axhline(0, color="k", lw=.8)
ax.set_title("Deseasonalised temperature anomaly by continent (3-month rolling mean)"); ax.set_ylabel("°C"); ax.set_xlabel("")
savefig("clim_03_anomaly_trends")
tr = []
for c in CONT + ["Global"]:
    s = (an[c] if c != "Global" else df.groupby("ym")["anom"].mean()).dropna()
    t = (s.index.year + (s.index.month - 1) / 12).values; r = stats.linregress(t, s.values)
    tr.append({"region": c, "trend_C_per_year": r.slope, "ci95_half_width": 1.96 * r.stderr, "r": r.rvalue, "months": len(s)})
tr = pd.DataFrame(tr).round(3); tr.to_csv(TAB / "climate_trends.csv", index=False)
jan_oct = df[df.month <= 10]
yoy = jan_oct[jan_oct.year.isin([2025, 2026])].groupby(["continent", "year"])[["temp", "precip_mm"]].mean().unstack()
yoy_t = pd.DataFrame({"temp_2025": yoy["temp"][2025], "temp_2026": yoy["temp"][2026]}); yoy_t["diff_C"] = yoy_t["temp_2026"] - yoy_t["temp_2025"]
yoy_t["precip_2025"] = yoy["precip_mm"][2025]; yoy_t["precip_2026"] = yoy["precip_mm"][2026]; yoy_t["precip_diff_mm"] = yoy_t["precip_2026"] - yoy_t["precip_2025"]
yoy_t.round(3).to_csv(TAB / "climate_yoy_jan_oct.csv")
plt.figure(figsize=(8, 3.6)); yoy_t.loc[CONT, "diff_C"].plot.barh(color="C3"); plt.axvline(0, color="k", lw=.8)
plt.title("Jan-Oct 2026 minus Jan-Oct 2025: mean temperature"); plt.xlabel("°C"); savefig("clim_04_yoy_temperature")

# =============================== B. ENVIRONMENTAL IMPACT (AIR QUALITY) ========================
aq = ["air_quality_PM2.5", "air_quality_PM10", "air_quality_Carbon_Monoxide", "air_quality_Nitrogen_dioxide",
      "air_quality_Sulphur_dioxide", "air_quality_Ozone"]
aqs = [a.replace("air_quality_", "") for a in aq]
wx = ["temp", "humidity", "wind_kph", "pressure_mb", "precip_mm", "cloud", "visibility_km", "uv_index"]
for a in aq: df[a + "_l"] = np.log1p(df[a])
L = [a + "_l" for a in aq]
pooled = df[L + wx].corr(method="spearman").loc[L, wx]; pooled.index = aqs
dev = df[L + wx] - df.groupby("location_id")[L + wx].transform("mean")      # remove between-city differences
within = dev.corr(method="spearman").loc[L, wx]; within.index = aqs
fig, ax = plt.subplots(1, 2, figsize=(15, 4.3), sharey=True)
sns.heatmap(pooled, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-.6, vmax=.6, ax=ax[0]); ax[0].set_title("Pooled Spearman (between + within cities)")
sns.heatmap(within, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-.6, vmax=.6, ax=ax[1]); ax[1].set_title("Within-city Spearman (day-to-day variation)")
savefig("aq_01_correlations")
pooled.round(3).to_csv(TAB / "aq_corr_pooled.csv"); within.round(3).to_csv(TAB / "aq_corr_within_city.csv")

# rain wash-out and wind dilution
loc_rain = df.groupby(["location_id", "wet"])["air_quality_PM2.5_l"].mean().unstack().dropna()
diff = (loc_rain[1] - loc_rain[0]); out["rain_lower_pm25_share"] = float((diff < 0).mean()); out["rain_median_log_diff"] = float(diff.median())
out["rain_pm25_pct_change"] = float((np.expm1(loc_rain[1]).div(np.expm1(loc_rain[0])) - 1).median() * 100)
bins = pd.cut(df["wind_kph"], [0, 5, 10, 15, 20, 30, 300]); w = dev["air_quality_PM2.5_l"].groupby(bins).mean()
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
w.plot.bar(ax=ax[0], color="C0"); ax[0].set_title("Within-city PM2.5 vs wind speed"); ax[0].set_ylabel("log-PM2.5 deviation"); ax[0].set_xlabel("wind (kph)")
diff.plot.hist(bins=30, ax=ax[1], color="C2"); ax[1].axvline(0, color="k"); ax[1].set_title("Rain vs dry: change in log-PM2.5 per city")
m = df.assign(d=dev["air_quality_PM2.5_l"]).groupby(["month", "hemisphere"])["d"].mean().unstack(); m.plot(ax=ax[2], marker="o"); ax[2].set_title("Seasonal cycle of PM2.5 (within-city)"); ax[2].axhline(0, color="k", lw=.5)
savefig("aq_02_mechanisms")
ctry = df.groupby("country")["air_quality_PM2.5"].agg(["median", "size"]); ctry = ctry[ctry["size"] >= 500].sort_values("median", ascending=False)
ctry.head(10).round(1).to_csv(TAB / "aq_top_pm25_countries.csv"); ctry.tail(5).round(1).to_csv(TAB / "aq_cleanest_countries.csv")
cont_aq = df.groupby("continent").agg(PM25_median=("air_quality_PM2.5", "median"), PM10_median=("air_quality_PM10", "median"),
                                      share_epa_ge3=("air_quality_us-epa-index", lambda s: (s >= 3).mean() * 100)).loc[CONT].round(1)
cont_aq.to_csv(TAB / "aq_by_continent.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
t = pd.concat([ctry.head(10), ctry.tail(5)]); sns.barplot(x=t["median"], y=t.index, ax=ax[0], color="C4"); ax[0].set_title("Median PM2.5 - most / least polluted countries (µg/m³)")
ax[0].axvline(15, color="red", ls="--", lw=1); ax[0].text(15.5, 0.1, "WHO 24h guideline 15", color="red", fontsize=8)
cont_aq["share_epa_ge3"].plot.barh(ax=ax[1], color="C3"); ax[1].set_title("% observations with US-EPA index >= 3 (unhealthy for sensitive groups+)")
savefig("aq_03_countries_continents")

# =============================== C. FEATURE IMPORTANCE ========================================
d = df.sort_values(["location_id", "last_updated"]).reset_index(drop=True)
g = d.groupby("location_id")
d["y_next"] = g["temp"].shift(-1); d["dt_next"] = (g["last_updated"].shift(-1) - d["last_updated"]).dt.total_seconds() / 3600
d["d_temp_24h"] = g["temp"].diff(); d["d_pressure_24h"] = g["pressure_mb"].diff(); d["d_humidity_24h"] = g["humidity"].diff()
d["doy_sin"] = np.sin(2 * np.pi * d["doy"] / 365.25); d["doy_cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)
d["pm25_log"] = d["air_quality_PM2.5_l"]
F1 = ["temp", "humidity", "pressure_mb", "wind_kph", "cloud", "precip_mm", "visibility_km", "uv_index", "pm25_log",
      "d_temp_24h", "d_pressure_24h", "d_humidity_24h", "latitude", "longitude", "doy_sin", "doy_cos", "snapshot_hour", "moon_illumination"]
# exclude rows whose temperature (now, previous or next day) was repaired by imputation
imp = d["temp_imputed"] | g["temp_imputed"].shift(1, fill_value=False) | g["temp_imputed"].shift(-1, fill_value=False)
mask = d["dt_next"].between(12, 36) & d[F1 + ["y_next"]].notna().all(axis=1) & ~imp
t1 = d[mask].copy(); t1["y"] = t1["y_next"] - t1["temp"]         # target: next-day temperature CHANGE
# same cutoff used to fit the diurnal correction, so test rows never influence it
cut = pd.Timestamp(META["fit_cutoff"]); tr1, te1 = t1[t1["date"] < cut], t1[t1["date"] >= cut]
P = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)

def importance_suite(tr, te, feats, ytr, yte, tag, n_perm=15000, n_shap=1500):
    mdl = lgb.LGBMRegressor(**P).fit(tr[feats], tr[ytr])
    pred = mdl.predict(te[feats]); res = {"R2": r2_score(te[yte], pred), "MAE": mean_absolute_error(te[yte], pred)}
    s = te.sample(min(n_perm, len(te)), random_state=SEED)
    gain = pd.Series(mdl.booster_.feature_importance("gain"), index=feats); gain /= gain.sum()
    perm = permutation_importance(mdl, s[feats], s[yte], n_repeats=4, random_state=SEED, scoring="r2", n_jobs=1)
    perm = pd.Series(perm.importances_mean, index=feats).clip(lower=0); perm /= perm.sum()
    sh = shap.TreeExplainer(mdl).shap_values(s[feats].iloc[:n_shap]); shap_imp = pd.Series(np.abs(sh).mean(0), index=feats); shap_imp /= shap_imp.sum()
    mi = pd.Series(mutual_info_regression(s[feats].iloc[:8000], s[yte].iloc[:8000], random_state=SEED), index=feats); mi /= mi.sum()
    sp = pd.Series({f: abs(stats.spearmanr(s[f], s[yte])[0]) for f in feats}); sp /= sp.sum()
    imp = pd.DataFrame({"LightGBM gain": gain, "Permutation": perm, "SHAP": shap_imp, "Mutual info": mi, "|Spearman|": sp})
    imp["mean_rank"] = imp.rank(ascending=False).mean(axis=1)
    imp.sort_values("mean_rank").round(4).to_csv(TAB / f"feature_importance_{tag}.csv")
    # figures
    order = imp.sort_values("mean_rank").index[:12]
    fig, ax = plt.subplots(figsize=(11, 5)); imp.loc[order, ["LightGBM gain", "Permutation", "SHAP", "Mutual info", "|Spearman|"]].iloc[::-1].plot.barh(ax=ax, width=.8)
    ax.set_title(f"Feature importance by technique (normalised) - {tag}"); ax.set_xlabel("share of total importance"); savefig(f"fi_{tag}_techniques")
    plt.figure(); shap.summary_plot(sh, s[feats].iloc[:n_shap], show=False, max_display=12); plt.title(f"SHAP summary - {tag}"); savefig(f"fi_{tag}_shap")
    return res, imp, mdl

res1, imp1, m1 = importance_suite(tr1, te1, F1, "y", "y", "next_day_temp_change")
# level metrics for same model: reconstruct temperature and compare to persistence
lvl = r2_score(te1["y_next"], te1["temp"] + m1.predict(te1[F1])); pers = r2_score(te1["y_next"], te1["temp"])
res1.update({"R2_level_model": lvl, "R2_level_persistence": pers, "MAE_level_model": mean_absolute_error(te1["y_next"], te1["temp"] + m1.predict(te1[F1])),
             "MAE_level_persistence": mean_absolute_error(te1["y_next"], te1["temp"]), "n_train": len(tr1), "n_test": len(te1)})
print("T1 next-day temp change:", {k: round(v, 3) for k, v in res1.items()})

F2 = ["temp", "humidity", "pressure_mb", "wind_kph", "cloud", "precip_mm", "visibility_km", "uv_index", "latitude", "longitude",
      "doy_sin", "doy_cos", "snapshot_hour", "moon_illumination"]
t2 = d.dropna(subset=F2 + ["pm25_log"]); tr2, te2 = t2[t2["date"] < cut], t2[t2["date"] >= cut]
res2, imp2, m2 = importance_suite(tr2, te2, F2, "pm25_log", "pm25_log", "log_pm25")
print("T2 log PM2.5 (weather+geography only):", {k: round(v, 3) for k, v in res2.items()})
pd.DataFrame({"next_day_temp_change": res1, "log_pm25": res2}).round(4).to_csv(TAB / "feature_importance_model_scores.csv")

# =============================== D. SPATIAL ANALYSIS & GEOGRAPHIC PATTERNS ====================
loc = df.groupby("location_id").agg(country=("country", "first"), continent=("continent", "first"), lat=("latitude", "first"),
        lon=("longitude", "first"), temp=("temp", "mean"), temp_sd=("temp", "std"), precip=("precip_mm", "mean"), wet=("wet", "mean"),
        hum=("humidity", "mean"), cloud=("cloud", "mean"), wind=("wind_kph", "mean"), pres=("pressure_mb", "mean"),
        pm25=("air_quality_PM2.5", "median"), uv=("uv_index", "mean")).reset_index()
loc["abs_lat"] = loc["lat"].abs()
fig, ax = plt.subplots(3, 1, figsize=(12, 15))
for a, (c, cm, lab, vmax) in zip(ax, [("temp", "RdYlBu_r", "Mean temperature (°C)", None), ("wet", "Blues", "Share of observations with rain", loc["wet"].quantile(.97)),
                                      ("pm25", "YlOrRd", "Median PM2.5 (µg/m³)", loc["pm25"].quantile(.95))]):
    draw_world(a); s = a.scatter(loc["lon"], loc["lat"], c=loc[c], cmap=cm, s=34, edgecolor="k", linewidth=.2, vmax=vmax); plt.colorbar(s, ax=a, shrink=.7, label=lab); a.set_title(lab)
savefig("spatial_01_maps")

# Moran's I (k-nearest-neighbour weights, haversine distance, permutation test)
def haversine(lat, lon):
    la, lo = np.radians(lat), np.radians(lon); dlat = la[:, None] - la[None]; dlon = lo[:, None] - lo[None]
    a = np.sin(dlat / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None] * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
D = haversine(loc["lat"].values, loc["lon"].values); np.fill_diagonal(D, np.inf)
Wm = np.zeros_like(D); kn = np.argsort(D, axis=1)[:, :8]
for i in range(len(D)): Wm[i, kn[i]] = 1
Wm /= Wm.sum(1, keepdims=True)
rng = np.random.default_rng(SEED)
def moran(x):
    z = x - x.mean(); I = len(x) / Wm.sum() * (z @ Wm @ z) / (z @ z)
    perms = [len(x) / Wm.sum() * ((p := rng.permutation(z)) @ Wm @ p) / (z @ z) for _ in range(499)]
    return I, (1 + np.sum(np.array(perms) >= I)) / 500
mor = pd.DataFrame([{"variable": v, "morans_I": moran(loc[v].values)[0], "p_value": moran(loc[v].values)[1]} for v in ["temp", "precip", "hum", "pm25", "wind", "pres"]]).round(3)
mor.to_csv(TAB / "spatial_morans_i.csv", index=False)

# latitude gradient + continent comparison
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
sns.regplot(data=loc, x="abs_lat", y="temp", scatter_kws={"s": 18, "alpha": .6}, line_kws={"color": "C3"}, ax=ax[0]); ax[0].set_title("Mean temperature vs. |latitude|")
sns.boxplot(data=loc, x="continent", y="temp", order=CONT, ax=ax[1], color="C0"); ax[1].set_title("Location mean temperature by continent"); ax[1].tick_params(axis="x", rotation=30)
sns.boxplot(data=loc, x="continent", y="pm25", order=CONT, ax=ax[2], color="C4"); ax[2].set_yscale("log"); ax[2].set_title("Location median PM2.5 by continent"); ax[2].tick_params(axis="x", rotation=30)
savefig("spatial_02_gradients")
lat_fit = stats.linregress(loc["abs_lat"], loc["temp"]); out.update({"lat_slope_C_per_deg": lat_fit.slope, "lat_r2": lat_fit.rvalue ** 2})
# country extremes
cty = loc.groupby("country").agg(temp=("temp", "mean"), precip=("precip", "mean"), pm25=("pm25", "median"), n=("location_id", "size")).round(2)
cty.sort_values("temp").head(8).to_csv(TAB / "geo_coldest_countries.csv"); cty.sort_values("temp", ascending=False).head(8).to_csv(TAB / "geo_hottest_countries.csv")
cty.sort_values("precip", ascending=False).head(8).to_csv(TAB / "geo_wettest_countries.csv"); cty.sort_values("precip").head(8).to_csv(TAB / "geo_driest_countries.csv")
cont_tab = loc.groupby("continent").agg(locations=("location_id", "size"), temp=("temp", "mean"), precip=("precip", "mean"), humidity=("hum", "mean"), wind=("wind", "mean"), pm25=("pm25", "median")).loc[CONT].round(2)
cont_tab.to_csv(TAB / "geo_continent_summary.csv")

# climate regimes by clustering
feat = ["temp", "temp_sd", "hum", "precip", "cloud", "wind", "pres", "uv", "abs_lat"]
Xc = StandardScaler().fit_transform(loc[feat]); sil = {k: silhouette_score(Xc, KMeans(k, n_init=10, random_state=SEED).fit_predict(Xc)) for k in range(3, 8)}
pd.Series(sil, name="silhouette").rename_axis("k").round(3).to_csv(TAB / "spatial_silhouette_by_k.csv")
K = max(sil, key=sil.get); loc["cluster"] = KMeans(K, n_init=10, random_state=SEED).fit_predict(Xc)
prof = loc.groupby("cluster")[feat + ["pm25"]].mean().round(2); prof.insert(0, "n", loc.groupby("cluster").size())
prof["top_continents"] = loc.groupby("cluster")["continent"].agg(lambda s: ", ".join(s.value_counts().head(2).index)); prof.to_csv(TAB / "spatial_cluster_profiles.csv")
fig, ax = plt.subplots(figsize=(12, 5.5)); draw_world(ax)
sc = ax.scatter(loc["lon"], loc["lat"], c=loc["cluster"], cmap="tab10", s=40, edgecolor="k", linewidth=.2); ax.set_title(f"Climate regimes (k-means, k={K}, silhouette={sil[K]:.2f})")
ax.legend(*sc.legend_elements(), title="cluster", loc="lower left", ncol=K); savefig("spatial_03_climate_regimes")
loc.to_csv(TAB / "location_summary.csv", index=False)
out.update({"kmeans_k": K, "silhouette": sil[K]})
pd.Series(out).to_csv(TAB / "advanced_scalars.csv", header=["value"])
print(pd.Series(out).round(3).to_string()); print(mor.to_string()); print(tr.to_string()); print(prof.to_string())
