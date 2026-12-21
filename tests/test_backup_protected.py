"""scripts/backup_protected.py on a throwaway checkout with small stand-in files."""
import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("backup_protected", ROOT / "scripts" / "backup_protected.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    lines = []
    for path in [*B.check.PROTECTED_PATHS, "models/v2_recipe/seed30.pt"]:
        f = root / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(path.encode())
        lines.append((hashlib.sha256(path.encode()).hexdigest(), path))
    (root / "COORDINATOR.md").write_text(B.check.HASH_HEADING + "\n```sha256\n"
                                         + "\n".join(f"{h}  {p}" for h, p in lines[:-1]) + "\n```\n")
    (root / "FEATURES.md").write_text("notes")
    for name, rows in zip(B.MEMBER_LISTS, ([r for r in lines if "expanded" in r[1]], lines[-1:])):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("".join(f"{h} *{p}\n" for h, p in rows))
    return root


def test_copies_and_verifies_everything(repo, tmp_path, capsys):
    B.main([str(tmp_path / "b"), "--repo-root", str(repo)])
    assert f"{len(B.check.PROTECTED_PATHS) + 3} files" in capsys.readouterr().out
    assert (tmp_path / "b" / "models" / "v2_recipe" / "seed30.pt").read_bytes() == b"models/v2_recipe/seed30.pt"
    B.main([str(tmp_path / "b"), "--verify", "--repo-root", str(repo)])


def test_a_corrupt_source_copies_nothing(repo, tmp_path):
    (repo / "best_model.pt").write_bytes(b"corrupt")
    with pytest.raises(SystemExit, match="nothing copied"):
        B.main([str(tmp_path / "b"), "--repo-root", str(repo)])
    assert not (tmp_path / "b").exists()


def test_a_damaged_backup_is_reported_not_overwritten(repo, tmp_path):
    B.main([str(tmp_path / "b"), "--repo-root", str(repo)])
    (tmp_path / "b" / "best_model.pt").write_bytes(b"bit rot")
    with pytest.raises(SystemExit, match="NOT good"):
        B.main([str(tmp_path / "b"), "--repo-root", str(repo)])
    assert (tmp_path / "b" / "best_model.pt").read_bytes() == b"bit rot"


def test_changed_notes_keep_the_earlier_copy(repo, tmp_path):
    B.main([str(tmp_path / "b"), "--repo-root", str(repo)])
    (repo / "FEATURES.md").write_text("new notes")
    B.main([str(tmp_path / "b"), "--repo-root", str(repo)])
    assert (tmp_path / "b" / "FEATURES.md").read_text() == "new notes"
    assert [f.read_text() for f in (tmp_path / "b").glob("FEATURES.*.md")] == ["notes"]


def test_refuses_a_folder_inside_the_repo(repo):
    with pytest.raises(SystemExit):
        B.main([str(repo / "backup"), "--repo-root", str(repo)])
