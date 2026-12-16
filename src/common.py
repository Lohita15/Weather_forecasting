"""Shared paths, plotting style and helpers."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "GlobalWeatherRepository.csv"
CLEAN = ROOT / "data" / "processed" / "weather_clean.parquet"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
GEOJSON = ROOT / "assets" / "world_countries.geo.json"
for p in (FIG, TAB, CLEAN.parent):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
                     "axes.titleweight": "bold"})


def savefig(name):
    plt.savefig(FIG / f"{name}.png")
    plt.close()


def draw_world(ax, color="#e6e6e6", edge="white"):
    """Draw country outlines from the bundled GeoJSON (no geopandas needed)."""
    import json
    from matplotlib.patches import Polygon
    from matplotlib.collections import PatchCollection
    gj = json.loads(GEOJSON.read_text(encoding="utf-8"))
    patches = []
    for f in gj["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            patches.append(Polygon(poly[0], closed=True))
    ax.add_collection(PatchCollection(patches, facecolor=color, edgecolor=edge, linewidth=0.3))
    ax.set_xlim(-180, 180); ax.set_ylim(-58, 80); ax.set_aspect("equal")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")


def stable_panel(df, min_cov=0.95):
    """Locations observed on >= min_cov of all days (constant composition => unbiased aggregate)."""
    n_days = df["date"].nunique()
    cov = df.groupby("location_id")["date"].nunique() / n_days
    return cov[cov >= min_cov].index


def daily_series(df, cols=("temperature_celsius", "temperature_adj", "precip_mm", "humidity", "pressure_mb", "snapshot_hour"),
                 min_day_cov=0.9):
    """Global daily mean over the stable panel.

    * under-covered days (< min_day_cov of the panel) are set to NaN;
    * days whose temperature was repaired by imputation (corrupted collection day) have their TEMPERATURE columns set to NaN;
    * NOTHING is interpolated here, so no future information can leak into a value. Models that need a gap-free
      series use `causal_fill` (forward-fill only); evaluation ignores the NaN days."""
    panel = stable_panel(df)
    d = df[df["location_id"].isin(panel)]
    g = d.groupby("date")[list(cols)].mean()
    g["n"] = d.groupby("date")["location_id"].nunique()
    g.loc[g["n"] < min_day_cov * len(panel), list(cols)] = float("nan")
    if "temp_imputed" in d.columns:
        share = d.groupby("date")["temp_imputed"].mean().reindex(g.index)
        bad = share > 0.5
        g.loc[bad, [c for c in cols if "temperature" in c]] = float("nan")
    g = g.asfreq("D")
    g["n"] = g["n"].fillna(0).astype(int)
    return g, len(panel)


def causal_fill(y, limit=3):
    """Forward-fill short gaps using only PAST values (no look-ahead)."""
    return y.ffill(limit=limit)
