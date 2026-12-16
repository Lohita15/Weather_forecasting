"""Convert REPORT.md into a single self-contained REPORT.html (images embedded as base64)."""
import base64, re, markdown
from common import ROOT

md = (ROOT / "REPORT.md").read_text(encoding="utf-8")
def embed(m):
    alt, path = m.group(1), m.group(2)
    data = base64.b64encode((ROOT / path).read_bytes()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'
md = re.sub(r"!\[(.*?)\]\((.*?)\)", embed, md)
body = markdown.markdown(md, extensions=["tables", "fenced_code"])
css = """body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#222}
img{max-width:100%;height:auto;display:block;margin:1rem auto 0}table{border-collapse:collapse;margin:1rem 0;font-size:.88rem;display:block;overflow-x:auto}
th,td{border:1px solid #ccc;padding:4px 8px;text-align:right}th{background:#f2f2f2}td:first-child,th:first-child{text-align:left}
blockquote{background:#eef4ff;border-left:5px solid #2c5fd0;margin:1rem 0;padding:.8rem 1.2rem;border-radius:4px}
code{background:#f4f4f4;padding:1px 4px;border-radius:3px}pre{background:#f4f4f4;padding:1rem;overflow-x:auto}h1,h2{border-bottom:1px solid #ddd;padding-bottom:.3rem}em{color:#555}"""
(ROOT / "REPORT.html").write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Weather Trend Forecasting - Report</title><meta name='viewport' content='width=device-width,initial-scale=1'><style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")
print("REPORT.html written")
