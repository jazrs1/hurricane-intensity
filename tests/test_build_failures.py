"""A scan that exists but can't be downloaded is never recorded as a gap in the imagery, and a refreshed HURDAT2 file
never destroys the one it replaces. No network: S3 and requests are stubbed."""
import importlib.util
import sys
from datetime import timezone
from pathlib import Path

import pandas as pd
import pytest

from hurricane_intensity import crop, goes_index, hurdat2, pipeline

ROOT = Path(__file__).resolve().parents[1]
STORM = "AL012099"
TRACK = f"{STORM},              TESTC,      3,\n" + "".join(
    f"20990701, {h:02d}00,  , TS, 25.0N,  80.0W,  40, 1000,\n" for h in (0, 6, 12))


class Crop:
    bt = dqf = pd.DataFrame([[250.0]]).to_numpy()


@pytest.fixture
def build(tmp_path, monkeypatch):
    """run(process) builds STORM with crop.process_one_scan = process and returns its manifest."""
    track = tmp_path / "hurdat2.txt"
    track.write_text(TRACK)
    monkeypatch.setattr(pipeline, "RETRY_DELAYS_S", (0, 0))
    monkeypatch.setattr(goes_index, "make_anonymous_s3_client", lambda: None)
    monkeypatch.setattr(goes_index, "find_nearest_scan", lambda client, t, **kw: goes_index.ScanMatch(
        t.replace(tzinfo=timezone.utc), f"scan-{t:%H}", 0.0))
    monkeypatch.setattr(hurdat2, "download_hurdat2", lambda **kw: track)

    def run(process):
        monkeypatch.setattr(crop, "process_one_scan", process)
        return pd.read_csv(pipeline.run_pipeline(STORM, sample_interval="6h", out_root=tmp_path / "processed"))
    return run


def test_a_failed_download_is_crop_failed_not_missing_scan(build, capsys):
    def process(client, key, *a, **kw):
        if key == "scan-06":
            raise ConnectionError("network dropped")
        return Crop
    m = build(process)
    assert m["match_status"].tolist() == ["ok", "crop_failed", "ok"]
    assert m.loc[1, "source_key"] == "scan-06" and pd.isna(m.loc[1, "crop_path"])
    out = capsys.readouterr().out
    assert "skipped (no scan in tolerance): 0" in out and "FAILED (scan exists, download or crop failed): 1" in out


def test_a_transient_failure_is_retried(build):
    calls = []

    def process(client, key, *a, **kw):
        calls.append(key)
        if len(calls) < 3:
            raise ConnectionError("network dropped")
        return Crop
    assert build(process)["match_status"].tolist() == ["ok"] * 3
    assert calls == ["scan-00"] * 3 + ["scan-06", "scan-12"]


def test_a_bad_scan_is_not_retried(build):
    calls = []

    def process(client, key, *a, **kw):
        calls.append(key)
        raise ValueError("corrupt file")
    assert build(process)["match_status"].tolist() == ["crop_failed"] * 3 and len(calls) == 3


def test_batch_rebuilds_an_incomplete_storm_and_exits_1(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("build_batch", ROOT / "scripts" / "build_batch.py")
    bb = importlib.util.module_from_spec(spec)
    sys.modules["build_batch"] = bb  # its dataclass looks its module up
    spec.loader.exec_module(bb)
    statuses, built = iter([["ok", "crop_failed"], ["ok", "ok"]]), []

    def fake_build(atcf_id, out_root, **kw):
        built.append(atcf_id)
        path = Path(out_root) / atcf_id / "manifest.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"match_status": next(statuses), "offset_min": 0.0}).to_csv(path, index=False)
        return path
    monkeypatch.setattr(bb.pipeline, "run_pipeline", fake_build)
    monkeypatch.setattr(sys, "argv", ["build_batch.py", STORM, "--skip-existing", "--out-root", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        bb.main()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--accept-failed"])
    bb.main()  # accepted as it is
    monkeypatch.setattr(sys, "argv", sys.argv[:-1])
    assert e.value.code == 1 and "incomplete (1/2 matched)" in capsys.readouterr().out
    bb.main()  # not skipped: the gap is rebuilt
    bb.main()  # complete now: skipped
    assert built == [STORM, STORM]


def test_forced_hurdat2_refresh_keeps_the_previous_file(tmp_path, monkeypatch):
    cache = tmp_path / "hurdat2_atlantic.txt"
    cache.write_bytes(b"the labels every result used")

    class Response:
        text = "a newer revision"

        def raise_for_status(self):
            pass
    monkeypatch.setattr(hurdat2.requests, "get", lambda *a, **kw: Response())
    hurdat2.download_hurdat2(url="https://example.invalid/h.txt", cache_path=cache, force=True)
    backups = list(tmp_path.glob("hurdat2_atlantic.txt.*.bak"))
    assert cache.read_text() == "a newer revision"
    assert [b.read_bytes() for b in backups] == [b"the labels every result used"]

    Response.text = ""
    with pytest.raises(ValueError, match="empty"):
        hurdat2.download_hurdat2(url="https://example.invalid/h.txt", cache_path=cache, force=True)
    assert cache.read_text() == "a newer revision"
