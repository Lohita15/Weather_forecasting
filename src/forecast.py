"""Step 4 - Time-series forecasting (uses `last_updated`).

Target series: global daily mean temperature and precipitation over a *stable panel* of locations.

Part A  Long-range (90-day-ahead) forecasting with walk-forward validation (3 folds of 90 days).
        Models: Naive, Seasonal-Naive, Harmonic regression, SARIMAX(+Fourier), LightGBM.
        Ensembles: equal-weight average and NNLS-stacked weights learned on folds 1-2 only;
        fold 3 (the most recent 90 days) is the untouched test set.
Part B  One-day-ahead forecasting on the same last 90 days (Persistence, Ridge, LightGBM, SARIMAX, ensemble).
Part C  Forward forecast beyond the end of the data (next 90 days) with the equal-weight ensemble.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.optimize import nnls
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
import lightgbm as lgb
from common import CLEAN, TAB, savefig, daily_series, causal_fill, SEED

H = 90
K = 3


def fourier(idx, k=K):
    t = np.asarray(idx.dayofyear) / 365.25
    cols = {}
    for i in range(1, k + 1):
        cols[f"sin{i}"] = np.sin(2 * np.pi * i * t); cols[f"cos{i}"] = np.cos(2 * np.pi * i * t)
    return pd.DataFrame(cols, index=idx)


def metrics(y, p, mape=True, mask=None):
    """Scores only on days whose target was actually observed (mask); repaired / imputed days are excluded."""
    if mask is not None:
        y, p = np.asarray(y)[mask], np.asarray(p)[mask]
    out = {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)), "R2": r2_score(y, p),
           "Bias": float(np.mean(p - y))}
    if mape:
        out["MAPE_%"] = float(np.mean(np.abs((y - p) / y)) * 100)
    return out


# ------------------------------- Part A models (multi-step) ---------------------------------
def m_naive(y, fidx):
    return np.repeat(y.iloc[-1], len(fidx))

def m_snaive(y, fidx):
    ref = y.reindex(fidx - pd.Timedelta(days=365))
    return ref.fillna(y.mean()).values

def m_harmonic(y, fidx):
    return LinearRegression().fit(fourier(y.index), y).predict(fourier(fidx))

def m_sarimax(y, fidx):
    r = SARIMAX(y, exog=fourier(y.index), order=(1, 0, 1), trend="c").fit(disp=False, maxiter=200)
    f = r.get_forecast(len(fidx), exog=fourier(fidx))
    m_sarimax.ci = f.conf_int(alpha=0.2).values
    return f.predicted_mean.values

def lgb_feats(y, idx):
    lag = y.reindex(idx - pd.Timedelta(days=365)).values
    lag7 = pd.Series(y.reindex(pd.date_range(idx.min() - pd.Timedelta(days=368), idx.max() - pd.Timedelta(days=362))).values,
                     index=pd.date_range(idx.min() - pd.Timedelta(days=368), idx.max() - pd.Timedelta(days=362))
                     ).rolling(7, center=True, min_periods=3).mean()
    l7 = lag7.reindex(idx - pd.Timedelta(days=365)).values
    X = fourier(idx).copy(); X["doy"] = idx.dayofyear; X["lag365"] = lag; X["lag365_ma7"] = l7
    return X

def m_lgbm(y, fidx):
    Xtr = lgb_feats(y, y.index).dropna()
    mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=8, subsample=0.8,
                            subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    mdl.fit(Xtr, y.loc[Xtr.index])
    return mdl.predict(lgb_feats(y, fidx))

MODELS = {"Naive": m_naive, "SeasonalNaive": m_snaive, "Harmonic": m_harmonic, "SARIMAX": m_sarimax, "LightGBM": m_lgbm}
BASE = ["SeasonalNaive", "Harmonic", "SARIMAX", "LightGBM"]   # ensemble members


def walk_forward(y, y_obs):
    n = len(y); folds = []
    for k, o in enumerate([n - 3 * H, n - 2 * H, n - H], 1):
        tr, te = y.iloc[:o], y.iloc[o:o + H]
        preds = {name: f(tr, te.index) for name, f in MODELS.items()}
        ci = m_sarimax.ci if hasattr(m_sarimax, "ci") else None
        folds.append({"k": k, "train": tr, "test": te, "mask": y_obs.reindex(te.index).notna().values, "preds": pd.DataFrame(preds, index=te.index), "ci": ci})
    # stacking weights from folds 1-2 only (no look-ahead into fold 3)
    A = np.vstack([f["preds"][BASE].values[f["mask"]] for f in folds[:2]]); b = np.concatenate([f["test"].values[f["mask"]] for f in folds[:2]])
    w, _ = nnls(A, b); w = w / w.sum() if w.sum() > 0 else np.ones(len(BASE)) / len(BASE)
    weights = pd.Series(w, index=BASE)
    for f in folds:
        f["preds"]["Ensemble_Avg"] = f["preds"][BASE].mean(axis=1)
        f["preds"]["Ensemble_Stacked"] = (f["preds"][BASE] * weights).sum(axis=1)
    return folds, weights


def summarise(folds, mape):
    rows = []
    for f in folds:
        for m in f["preds"]:
            rows.append({"fold": f["k"], "model": m, **metrics(f["test"].values, f["preds"][m].values, mape, f["mask"])})
    res = pd.DataFrame(rows)
    return res


# ------------------------------- Part B (one-day-ahead) -------------------------------------
def one_step(y, y_obs, mape):
    n = len(y); o = n - H
    lags = [1, 2, 3, 7, 14]
    def feats(idx):
        X = fourier(idx).copy()
        for l in lags: X[f"lag{l}"] = y.shift(l).reindex(idx).values
        X["ma7"] = y.shift(1).rolling(7).mean().reindex(idx).values
        return X
    Xall = feats(y.index); tr_idx = y.index[:o][max(lags):]; te_idx = y.index[o:]
    preds = {"Persistence": y.shift(1).reindex(te_idx).values}
    preds["Ridge"] = Ridge(alpha=1.0).fit(Xall.loc[tr_idx], y.loc[tr_idx]).predict(Xall.loc[te_idx])
    mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=8, subsample=0.8,
                            subsample_freq=1, random_state=SEED, verbose=-1).fit(Xall.loc[tr_idx], y.loc[tr_idx])
    preds["LightGBM"] = mdl.predict(Xall.loc[te_idx])
    r = SARIMAX(y.iloc[:o], exog=fourier(y.index[:o]), order=(2, 0, 1), trend="c").fit(disp=False, maxiter=200)
    r2 = r.apply(y, exog=fourier(y.index))
    preds["SARIMAX"] = r2.get_prediction(start=te_idx[0], dynamic=False).predicted_mean.values
    P = pd.DataFrame(preds, index=te_idx)
    P["Ensemble_Avg"] = P[["Ridge", "LightGBM", "SARIMAX"]].mean(axis=1)
    te = y.loc[te_idx]; mask = y_obs.reindex(te_idx).notna().values
    return P, te, pd.DataFrame([{"model": m, **metrics(te.values, P[m].values, mape, mask)} for m in P])


# ------------------------------- run both targets -------------------------------------------
df = pd.read_parquet(CLEAN)
daily, n_panel = daily_series(df)
targets = {"temperature": (daily["temperature_adj"], True, "°C"),          # primary: snapshot-hour corrected
           "precipitation": (daily["precip_mm"], False, "mm"),
           "temperature_raw": (daily["temperature_celsius"], True, "°C")}   # for comparison (shows the artefact)
allA, allB, summaryA, fut_all = [], [], {}, {}
for name, (y, mape, unit) in targets.items():
    y_obs = y.asfreq("D"); y = causal_fill(y_obs)          # forward-fill only: no look-ahead
    folds, w = walk_forward(y, y_obs); res = summarise(folds, mape)
    res.insert(0, "target", name); allA.append(res)
    w.to_csv(TAB / f"ensemble_weights_{name}.csv", header=["weight"])
    P, te, resB = one_step(y, y_obs, mape); resB.insert(0, "target", name); allB.append(resB)
    last = folds[-1]
    summaryA[name] = (y_obs, folds, w, last, P, te)
    print(f"\n=== {name} | stacked weights:", w.round(2).to_dict())
    print(res[res.fold == 3].set_index("model").round(3).to_string())
    print("1-step:\n", resB.set_index("model").round(3).to_string())

A = pd.concat(allA); B = pd.concat(allB)
A.to_csv(TAB / "forecast_metrics_multistep_by_fold.csv", index=False)
A.groupby(["target", "model"])[["MAE", "RMSE", "R2", "MAPE_%"]].mean().round(3).to_csv(TAB / "forecast_metrics_multistep_mean_of_folds.csv")
A[A.fold == 3].drop(columns="fold").round(3).to_csv(TAB / "forecast_metrics_multistep_test.csv", index=False)
B.round(3).to_csv(TAB / "forecast_metrics_one_step_test.csv", index=False)

# ------------------------------- Figures ------------------------------------------------------
for name, (y, folds, w, last, P, te) in summaryA.items():
    unit = targets[name][2]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    hist = y.iloc[-(H + 150):]      # y here is the observed series (NaN on excluded days)
    ax.plot(hist.index, hist.values, color="k", lw=1.2, label="actual")
    for m, c in [("SeasonalNaive", "C7"), ("Harmonic", "C0"), ("SARIMAX", "C1"), ("LightGBM", "C2"), ("Ensemble_Avg", "C3")]:
        ax.plot(last["preds"].index, last["preds"][m], lw=2.2 if m.startswith("Ens") else 1.2, color=c, label=m, alpha=.95)
    if name == "temperature" and last["ci"] is not None:
        ax.fill_between(last["preds"].index, last["ci"][:, 0], last["ci"][:, 1], color="C1", alpha=.12, label="SARIMAX 80% interval")
    ax.axvline(last["test"].index[0], ls="--", color="grey"); ax.set_ylabel(unit)
    ax.set_title(f"{name.title()} - 90-day-ahead forecast on the held-out last 90 days"); ax.legend(ncol=4, fontsize=8)
    savefig(f"fc_01_multistep_{name}")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(te.index, y.reindex(te.index).values, color="k", lw=1.5, label="actual")
    for m in ["Persistence", "Ridge", "LightGBM", "SARIMAX", "Ensemble_Avg"]:
        ax.plot(P.index, P[m], lw=2 if m.startswith("Ens") else 1, label=m, alpha=.9)
    ax.set_title(f"{name.title()} - one-day-ahead forecasts (last 90 days)"); ax.set_ylabel(unit); ax.legend(ncol=5, fontsize=8)
    savefig(f"fc_02_onestep_{name}")

# metric comparison + residual plot (temperature)
t = A[A.target == "temperature"]
piv = t.pivot(index="model", columns="fold", values="RMSE").loc[["Naive", "SeasonalNaive", "Harmonic", "SARIMAX", "LightGBM", "Ensemble_Avg", "Ensemble_Stacked"]]
piv.plot.bar(figsize=(10, 4.2), width=.8); plt.ylabel("RMSE (°C)"); plt.title("Temperature 90-day RMSE per walk-forward fold (fold 3 = test)")
plt.xticks(rotation=25, ha="right"); savefig("fc_03_rmse_by_fold")
yT, foldsT, wT, lastT, PT, teT = summaryA["temperature"]
res = (lastT["test"] - lastT["preds"]["Ensemble_Avg"])[lastT["mask"]]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); ax[0].plot(res.index, res.values); ax[0].axhline(0, color="k", lw=.8); ax[0].set_title("Residuals - equal-weight ensemble (test)")
ax[1].hist(res.values, bins=20, color="C3", alpha=.8); ax[1].set_title("Residual distribution"); savefig("fc_04_residuals")

# ------------------------------- Part C: forward forecast -----------------------------------
fc_rows = []
for name, (y, mape, unit) in targets.items():
    if name == "temperature_raw": continue
    y = causal_fill(y.asfreq("D"))
    w = pd.read_csv(TAB / f"ensemble_weights_{name}.csv", index_col=0)["weight"]
    fidx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=H)
    ext = pd.concat([y, pd.Series(np.nan, index=fidx)])
    P = pd.DataFrame({m: MODELS[m](y, fidx) for m in BASE}, index=fidx)
    ci = m_sarimax.ci
    out = pd.DataFrame({"date": fidx, "target": name, "forecast": P.mean(axis=1).values,   # equal-weight ensemble (NNLS stacking collapsed onto one model)
                        "sarimax_lo80": ci[:, 0], "sarimax_hi80": ci[:, 1]})
    fc_rows.append(out)
ISSUED = df["date"].max().date()      # last day of data available when the forecast was made
fc = pd.concat(fc_rows); fc.insert(0, "issued_with_data_through", str(ISSUED)); fc.round(3).to_csv(TAB / "future_forecast_90d.csv", index=False)
# archive a dated copy so the forecast can later be scored against data that arrives after it was issued
(TAB / "archive").mkdir(exist_ok=True)
fc.round(3).to_csv(TAB / "archive" / f"future_forecast_issued_{df['date'].max().date()}.csv", index=False)
fig, ax = plt.subplots(2, 1, figsize=(12, 7))
for a, (name, (y, mape, unit)) in zip(ax, [(k, v) for k, v in targets.items() if k != "temperature_raw"]):
    f = fc[fc.target == name]; y = y.asfreq("D")
    a.plot(y.index[-300:], y.iloc[-300:], color="k", lw=1, label="history")
    a.plot(f["date"], f["forecast"], color="C3", lw=2, label="equal-weight ensemble forecast")
    if name == "temperature": a.fill_between(f["date"], f["sarimax_lo80"], f["sarimax_hi80"], color="C3", alpha=.15, label="80% interval (SARIMAX)")
    a.set_title(f"Forecast issued with data through {ISSUED} (next 90 days) - global mean {name}")
    a.axvline(pd.Timestamp(ISSUED), ls="--", color="grey"); a.text(pd.Timestamp(ISSUED), a.get_ylim()[1], " forecast origin", va="top", fontsize=8, color="grey"); a.set_ylabel(unit); a.legend()
savefig("fc_05_future_forecast")
print("\nforecast window:", fc["date"].min().date(), "->", fc["date"].max().date())
print(pd.read_csv(TAB / "forecast_metrics_multistep_mean_of_folds.csv").query("target=='temperature'").to_string())
