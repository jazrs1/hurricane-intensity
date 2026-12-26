"""snapshot_atcf.py with made-up files: complete or nothing, once only, and no record ever printed."""

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("snapshot_atcf", Path(__file__).resolve().parents[1] / "scripts/snapshot_atcf.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

DECK = b"AL, 01, 2026061700, , BEST, 0, 200N, 900W, SECRETWIND\n"


def site(b=(1, 2), a=(1, 2), archived=False):
    pages = {}
    link = lambda names: "".join(f'<a href="{n}">{n}</a> 2026-06-18 2.8K\n' for n in names).encode()  # noqa: E731
    bn = [f"bal{n:02d}2026.dat" + (".gz" if archived else "") for n in b]
    an = [f"aal{n:02d}2026.dat.gz" for n in a]
    noise = ["bal902026.dat", "bep012026.dat", "bal012025.dat"]
    pages["btk/"] = link(noise + ([] if archived else bn))
    pages["aid_public/"] = link([] if archived else an)
    pages["archive/2026/"] = link(bn + an if archived else [])
    for n in bn + an:
        folder = "archive/2026/" if archived else ("btk/" if n[0] == "b" else "aid_public/")
        pages[folder + n] = gzip.compress(DECK) if n.endswith(".gz") else DECK
    pages = {S.ATCF + k: v for k, v in pages.items()}
    pages[S.TCR.format(year=2026)] = b'<a href="AL012026_Example.pdf">'
    return lambda url: (pages[url], "Thu, 18 Jun 2026 02:47:00 GMT")


@pytest.mark.parametrize("archived", [False, True])
def test_saves_exact_bytes_and_hashes(tmp_path, capsys, archived):
    out = tmp_path / "snap"
    m = S.snapshot(2026, out, 2, site(archived=archived))
    assert [f["storm"] for f in m["files"]] == ["AL012026", "AL022026"] * 2
    for f in m["files"]:
        assert hashlib.sha256((out / f["file"]).read_bytes()).hexdigest() == f["sha256"]
    assert m["tcr"]["report_published"] == {"AL012026": True, "AL022026": False}
    assert json.loads((out / "manifest.json").read_text()) == m
    assert "SECRET" not in capsys.readouterr().out and "SECRET" not in (out / "manifest.json").read_text()


@pytest.mark.parametrize("kw", [dict(b=(1,), a=(1,)), dict(b=(1, 3), a=(1, 3)), dict(a=(1,))])
def test_incomplete_season_writes_nothing(tmp_path, kw):
    with pytest.raises(SystemExit):
        S.snapshot(2026, tmp_path / "snap", 2, site(**kw))
    assert not list(tmp_path.iterdir())


def test_error_page_is_refused_and_a_snapshot_is_taken_once(tmp_path):
    good = site()
    bad = lambda u: (b"<html>busy</html>", None) if u.endswith("bal022026.dat") else good(u)  # noqa: E731
    with pytest.raises(SystemExit):
        S.snapshot(2026, tmp_path / "snap", 2, bad)
    S.snapshot(2026, tmp_path / "snap", 2, good)
    with pytest.raises(SystemExit, match="already exists"):
        S.snapshot(2026, tmp_path / "snap", 2, good)
