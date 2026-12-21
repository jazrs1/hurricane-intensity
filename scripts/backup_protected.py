"""Copy the files no one can regenerate to another disk, and prove the copy is good.

    python scripts/backup_protected.py E:\\hurricane-backup          # copy what is missing, then verify everything
    python scripts/backup_protected.py E:\\hurricane-backup --verify # verify an existing backup, copy nothing

The trained weights and the pinned HURDAT2 file are gitignored, so git holds only their hashes. This copies the files
listed under "Protected hashes" in COORDINATOR.md, every ensemble listed in a members_sha256.txt, COORDINATOR.md and
FEATURES.md. A file whose hash is wrong at the source stops the run before anything is copied; an existing backup
file is never overwritten. Exits 1 on any problem.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402

MEMBER_LISTS = ("results/ensemble/members_sha256.txt", "results/v2_recipe/members_sha256.txt")


def wanted(root):
    """{relative path: expected SHA-256} of everything to keep."""
    files = {path: digest for path, digest in check.load_expected(root / "COORDINATOR.md")}
    for name in MEMBER_LISTS:
        for line in (root / name).read_text().splitlines():
            if line.strip():
                digest, path = line.split(maxsplit=1)
                path = path.lstrip("*").strip().replace("\\", "/")
                if files.setdefault(path, digest) != digest:
                    raise SystemExit(f"{path}: {name} and COORDINATOR.md disagree on its hash")
    for name in check.TRUST_FILES:
        files[name] = check.sha256(root / name)
    return files


def problems(folder, files):
    return [f"{'missing' if not (folder / p).is_file() else 'wrong hash'}: {folder / p}" for p, digest in files.items()
            if not (folder / p).is_file() or check.sha256(folder / p) != digest]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dest", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--repo-root", help="checkout that holds models/ and data/ (default: found from git)")
    args = p.parse_args(argv)
    root = check.find_main_root(args.repo_root)
    dest = args.dest.resolve()
    if dest == root or dest.is_relative_to(root):
        p.error("the backup must be outside the repository")
    files = wanted(root)
    if not args.verify:
        bad = problems(root, files)
        if bad:
            raise SystemExit("nothing copied; the source has problems:\n  " + "\n  ".join(bad))
        for path in files:
            target = dest / path
            if path in check.TRUST_FILES and target.is_file() and check.sha256(target) != files[path]:
                old = target.with_name(f"{target.stem}.{check.sha256(target)[:12]}{target.suffix}")
                target.replace(old)  # the notes change over time: keep the earlier copy beside the new one
                print(f"kept the earlier {path} as {old.name}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".partial")  # an interrupted copy never looks finished
                shutil.copy2(root / path, partial)
                os.replace(partial, target)
    bad = problems(dest, files)
    if bad:
        raise SystemExit("the backup is NOT good:\n  " + "\n  ".join(bad))
    size = sum((dest / path).stat().st_size for path in files) / 1e6
    print(f"{len(files)} files, {size:.0f} MB, all hashes match: {dest}")


if __name__ == "__main__":
    main()
