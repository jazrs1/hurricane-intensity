"""The hand-written tables in site/index.html against the committed predictions they come from, and the frame-sheet
layout shared by scripts/build_ian_atlas.py and site/player.js."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
HTML = (SITE / "index.html").read_text(encoding="utf-8").replace("&minus;", "-")
FINAL = ROOT / "results" / "final_2025"
BANDS = {"Depression": (0, 34), "Tropical storm": (34, 64), "Category 1": (64, 83), "Category 2": (83, 96),
         "Category 3": (96, 113), "Category 4": (113, 137), "Category 5": (137, 999)}
# findings.md rounded three published cells twice (10.9746 -> 10.975 -> 10.98), so they sit 0.0054 from the value.
TOLERANCE = 0.006


@pytest.fixture(scope="module")
def runs():
    return {name: pd.read_csv(FINAL / f"{name}_2025.csv") for name in ("ensemble", "best_model")}


def row(name):
    cells = re.search(rf"<tr[^>]*><td>{name}</td>(.*?)</tr>", HTML, re.S).group(1)
    return [float(v) for v in re.findall(r">([+-]?\d+(?:\.\d+)?)<", cells)]


@pytest.mark.parametrize("name", BANDS)
def test_category_table(runs, name):
    lo, hi = BANDS[name]
    ens, old = (d[(d["truth"] >= lo) & (d["truth"] < hi)] for d in (runs["ensemble"], runs["best_model"]))
    want = [len(ens), old["abs_error"].mean(), ens["abs_error"].mean(), ens["signed_error"].mean()]
    assert row(name) == pytest.approx(want, abs=TOLERANCE)


@pytest.mark.parametrize("name", ["Dexter", "Erin", "Gabrielle", "Humberto", "Imelda", "Melissa"])
def test_storm_table(runs, name):
    ens, old = (d[d["storm_name"] == name.upper()] for d in (runs["ensemble"], runs["best_model"]))
    assert row(name) == pytest.approx([len(ens), old["abs_error"].mean(), ens["abs_error"].mean()], abs=TOLERANCE)


def test_headline_numbers(runs):
    for name, text in (("ensemble", "9.78 kt"), ("best_model", "12.13 kt")):
        assert f"{runs[name]['abs_error'].mean():.2f} kt" == text and f"<dd>{text}</dd>" in HTML


def test_the_still_frame_in_the_html_is_ians_peak():
    frames = json.loads((SITE / "frames" / "ian.json").read_text(encoding="utf-8"))["frames"]
    peak = max(frames, key=lambda f: f["truth"])
    assert f'src="frames/ian/{peak["index"]:03d}.png"' in HTML
    assert f'<span id="truth">{peak["truth"]:.0f}</span>' in HTML and f'<span id="pred">{peak["pred"]:.0f}</span>' in HTML


def test_ians_predictions_are_the_ensembles():
    frames = json.loads((SITE / "frames" / "ian.json").read_text(encoding="utf-8"))["frames"]
    d = pd.read_csv(ROOT / "results" / "ensemble" / "expanded10_h9.csv")
    pred = d[d["atcf_id"] == "AL092022"].sort_values("sample_time")["pred"]
    assert [f["pred"] for f in frames] == pytest.approx(pred.tolist(), abs=0.051)


def test_player_and_atlas_script_agree():
    layout = re.search(r"COLS = (\d+), ROWS = (\d+), SIZE = (\d+)", (SITE / "player.js").read_text()).groups()
    script = (ROOT / "scripts" / "build_ian_atlas.py").read_text()
    assert f"COLS, ROWS, SIZE, QUALITY = {', '.join(layout)}," in script
    n = len(list((SITE / "frames" / "ian").glob("*.png")))
    assert len(list((SITE / "frames").glob("ian-*.webp"))) == -(-n // (int(layout[0]) * int(layout[1])))
