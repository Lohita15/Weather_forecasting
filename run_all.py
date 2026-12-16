"""Run the whole pipeline end-to-end:  python run_all.py
Requires data/raw/GlobalWeatherRepository.csv (Kaggle: nelgiriyewithana/global-weather-repository)."""
import subprocess, sys, time
from pathlib import Path

SRC = Path(__file__).parent / "src"
if not (Path(__file__).parent / "data/raw/GlobalWeatherRepository.csv").exists():
    sys.exit("Put GlobalWeatherRepository.csv into data/raw/ first (see README).")
for script in ["clean.py", "eda.py", "anomaly.py", "forecast.py", "advanced.py", "build_report.py", "export_html.py"]:
    t = time.time(); print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, script], cwd=SRC, check=True)
    print(f"--- {script} finished in {time.time() - t:.0f}s")
print("\nDone. See REPORT.md / REPORT.html and outputs/.")
