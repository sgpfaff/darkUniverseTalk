"""Inject data files into widget templates -> self-contained widgets/<name>/index.html."""
from pathlib import Path
root = Path(__file__).resolve().parents[1]
jobs = {"orbits": {"__GALAXIES__": root / "data/galaxies.json"}}
for name, subs in jobs.items():
    html = (root / f"widgets/{name}/src.html").read_text()
    for key, path in subs.items():
        html = html.replace(key, path.read_text())
    (root / f"widgets/{name}/index.html").write_text(html)
    print("built", name, len(html), "bytes")
