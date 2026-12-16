"""Score an archived forward forecast against observations that arrived AFTER it was issued.

Usage (after downloading a newer Kaggle snapshot, re-running clean.py and eda.py on it):
    python score_saved_forecast.py [outputs/tables/archive/future_forecast_issued_YYYY-MM-DD.csv]
Only days after the issue date are scored, so this is a genuine out-of-sample check."""
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import CLEAN, TAB, savefig, daily_series

archive = sorted((TAB / "archive").glob("future_forecast_issued_*.csv"))
path = sys.argv[1] if len(sys.argv) > 1 else (archive[0] if archive else None)
if path is None:
    sys.exit("No archived forecast found in outputs/tables/archive/.")
path = pd.io.common.stringify_path(path)
fc = pd.read_csv(path, parse_dates=["date"]); issued = pd.Timestamp(str(path).split("_")[-1].replace(".csv", ""))
daily, _ = daily_series(pd.read_parquet(CLEAN))
series = {"temperature": daily["temperature_adj"], "precipitation": daily["precip_mm"]}
print(f"forecast issued with data through {issued.date()}; observed data now end {daily.dropna(subset=['precip_mm']).index.max().date()}")
rows = []
fig, ax = plt.subplots(len(series), 1, figsize=(11, 7))
for a, (t, g) in zip(ax, fc.groupby("target")):
    obs = series[t].reindex(g["date"]).values; ok = ~np.isnan(obs) & (g["date"].values > issued.to_datetime64())
    if ok.sum() == 0:
        print(f"{t}: no observed days after {issued.date()} yet"); continue
    e = g["forecast"].values[ok] - obs[ok]
    rows.append({"target": t, "n_days_scored": int(ok.sum()), "first_day": g["date"][ok].min().date(), "last_day": g["date"][ok].max().date(),
                 "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "Bias": e.mean()})
    a.plot(g["date"], g["forecast"], color="C3", label="forecast issued " + str(issued.date())); a.plot(g["date"], obs, color="k", label="observed")
    a.set_title(f"{t}: forecast vs observed"); a.legend()
if rows:
    out = pd.DataFrame(rows).round(3); out.to_csv(TAB / "forward_forecast_scores.csv", index=False); print(out.to_string(index=False)); savefig("fc_06_forward_forecast_scored")
else:
    plt.close()
