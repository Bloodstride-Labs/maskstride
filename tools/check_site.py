"""Verify benchmark values and all local static assets without a network."""
from html.parser import HTMLParser
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
site = root / "site"


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("src", "href") and value.startswith("./"):
                assert (site / value).is_file(), value


Links().feed((site / "index.html").read_text(encoding="utf8"))
raw = json.loads((root / "results.json").read_bytes())
summary = json.loads((site / "scores.json").read_bytes())
vision = json.loads((root / "vision-results.json").read_bytes())
images = [card for card in summary if card["mode"] == "image"]
assert len(images) == len(vision["cases"]) == 3
assert {row["case"] for row in images} == set(vision["cases"])
for card in images:
    data = vision["cases"][card["case"]]
    assert card["images"] == len(vision["images"]) == 8
    assert data.keys() == card["stats"].keys()
    for method, timings in data.items():
        ns = sorted(timings["ns"])
        assert len(ns) == vision["rounds"] == 100
        assert abs((ns[49]+ns[50])/2000 - card["stats"][method][0]) <= .001
        assert abs((ns[94]*.95 + ns[95]*.05)/1000 - card["stats"][method][1]) <= .001
summary = [card for card in summary if card["mode"] != "image"]
assert len(raw["results"]) == len(summary) == 15
for row, card in zip(raw["results"], summary, strict=True):
    for key in ("case", "mode", "pairs"):
        assert row[key] == card[key]
    assert row["stats"].keys() == card["stats"].keys()
    for key, stat in row["stats"].items():
        values = sorted(stat["ns"])
        assert len(values) == raw["rounds"] == 30
        median = (values[14] + values[15]) / 2000
        p95 = (values[27] * .45 + values[28] * .55) / 1000
        assert abs(median - card["stats"][key][0]) <= .001
        assert abs(p95 - card["stats"][key][1]) <= .001
print("Assets and all 96 benchmark summaries verified")

html = (site/"index.html").read_text(encoding="utf8")
scripts = (site/"app.js").read_text(encoding="utf8")
version = json.loads((root/"wasm/package.json").read_text())["version"]
assert raw["maskstride"] == vision["maskstride"] == version
assert f"v{version}" in html
assert f"pip install maskstride=={version}" in scripts
assert f"https://pypi.org/project/maskstride/{version}/" in html
npm_command = f"npm install maskstride@{version}"
for content in (scripts, html, (root/"README.md").read_text(encoding="utf8"),
                (root/"wasm/README.md").read_text(encoding="utf8")):
    assert npm_command in content
    assert "npm install https://github.com/Bloodstride-Labs/maskstride/" not in content
assert "https://www.npmjs.com/package/maskstride" in html
assert scripts.count(f"/download/v{version}/maskstride-{version}") == 2
for case in vision["cases"]:
    assert f'value="{case}"' in html
for unit in ("win_amd64", "linux_x86_64"):
    assert f"maskstride-{version}-cp311-abi3-{unit}.whl" in scripts
print("Release version, install commands and image benchmark selectors verified")

extra = json.loads((root / "image-comparison.json").read_text())
shown = json.loads((site / "image-comparison.json").read_text())
assert set(extra["cases"]) == set(shown) == {"measure", "threshold"}
for name, methods in extra["cases"].items():
    assert set(methods) == set(shown[name]) == {"Maskstride", "OpenCV", "NumPy", "Pillow"}
    for label, values in methods.items():
        samples = sorted(values)
        assert len(samples) == 100 and samples[0] > 0
        median, p95 = shown[name][label]
        assert abs(median - (samples[49]+samples[50])/2000) < .001
        assert abs(p95 - (samples[94]*.95+samples[95]*.05)/1000) < .001
print("Additional four-workflow image comparisons verified")
