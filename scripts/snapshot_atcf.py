"""Copy one season's Atlantic ATCF files from NHC, unread, for the 2026-2027 clean test
(reports/v2_survey/2026_clean_test/protocol_draft.md, section 2, "The route A snapshots").

    python scripts/snapshot_atcf.py 2026

Saves into snapshots/atcf_atlantic_<year>/: every b-deck (best track) and a-deck, NHC's list of Tropical Cyclone Reports, and
manifest.json with each file's SHA-256, source and times. It never prints or parses a record, because the snapshot stays unread
until the protocol's step 4. Nothing is written unless every file arrives, and an existing snapshot is never replaced.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATCF = "https://ftp.nhc.noaa.gov/atcf/"
TCR = "https://www.nhc.noaa.gov/data/tcr/index.php?season={year}&basin=atl"
MAX_MB = 90


def get(url: str) -> tuple[bytes, str | None]:
    import requests

    r = requests.get(url, timeout=120, headers={"User-Agent": "hurricane-intensity research snapshot"})
    r.raise_for_status()
    # .content undoes HTTP compression only; a .dat.gz file arrives as the .gz itself.
    return r.content, r.headers.get("Last-Modified")


def storms_listed(listing: str, kind: str, year: int) -> dict[int, str]:
    """{storm number: file name} for storms 1-49 (80-99 are test and invest numbers)."""
    names = set(re.findall(rf"\b({kind}al\d{{2}}{year}\.dat(?:\.gz)?)\b", listing))
    out: dict[int, str] = {}
    for n in sorted(names):  # .dat sorts before .dat.gz, so the plain file wins
        num = int(n[3:5])
        if 1 <= num <= 49:
            out.setdefault(num, n)
    return out


def looks_like_deck(name: str, data: bytes) -> bool:
    head = gzip.decompress(data) if name.endswith(".gz") else data
    return head[:3] == b"AL,"


def snapshot(year: int, out: Path, expect: int, fetch=get, now=None) -> dict:
    if out.exists():
        raise SystemExit(f"{out} already exists; a snapshot is taken once")
    stamp = lambda: (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    listings: dict[str, str] = {}

    def listing(folder: str) -> str:
        if folder not in listings:
            listings[folder] = fetch(ATCF + folder)[0].decode("utf-8", "replace")
        return listings[folder]

    plan, numbers = [], {}
    for kind, live in (("b", "btk/"), ("a", "aid_public/")):
        found = {n: live + f for n, f in storms_listed(listing(live), kind, year).items()}
        if len(found) < expect:  # NHC moves a finished season into its archive
            archive = f"archive/{year}/"
            for n, f in storms_listed(listing(archive), kind, year).items():
                found.setdefault(n, archive + f)
        numbers[kind] = sorted(found)
        plan += [(kind, n, found[n]) for n in sorted(found)]
    if numbers["b"] != list(range(1, len(numbers["b"]) + 1)) or len(numbers["b"]) < expect:
        raise SystemExit(f"expected at least {expect} b-decks numbered from 1, found {numbers['b']}")
    if numbers["a"] != numbers["b"]:
        raise SystemExit(f"a-decks {numbers['a']} don't match b-decks {numbers['b']}")

    tcr_url = TCR.format(year=year)
    tcr_page, _ = fetch(tcr_url)
    tcr_time = stamp()
    tcr_ids = set(re.findall(rf"AL(\d{{2}}){year}_", tcr_page.decode("utf-8", "replace")))

    files, blobs = [], {}
    for kind, n, path in plan:
        data, modified = fetch(ATCF + path)
        name = path.rsplit("/", 1)[1]
        if not looks_like_deck(name, data):
            raise SystemExit(f"{path} is not an ATCF file")
        blobs[name] = data
        files.append({"file": name, "kind": f"{kind}-deck", "storm": f"AL{n:02d}{year}", "url": ATCF + path,
                      "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "retrieved_utc": stamp(),
                      "last_modified": modified})
    blobs["tcr_index.html"] = tcr_page
    if sum(map(len, blobs.values())) > MAX_MB * 1e6:
        raise SystemExit(f"more than {MAX_MB} MB; ask John before committing this much")
    manifest = {
        "season": year, "basin": "Atlantic", "read": False, "files": files,
        "tcr": {"url": tcr_url, "file": "tcr_index.html", "sha256": hashlib.sha256(tcr_page).hexdigest(),
                "retrieved_utc": tcr_time,
                "report_published": {f"AL{n:02d}{year}": f"{n:02d}" in tcr_ids for n in numbers["b"]}},
    }
    blobs["manifest.json"] = (json.dumps(manifest, indent=1) + "\n").encode()
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name, data in blobs.items():
        (tmp / name).write_bytes(data)
    tmp.rename(out)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("year", type=int, choices=(2026, 2027))
    p.add_argument("--expect", type=int, default=10, help="fewest storms to accept (NHC listed 10 for 2026 on 9 December)")
    a = p.parse_args()
    out = ROOT / "snapshots" / f"atcf_atlantic_{a.year}"
    m = snapshot(a.year, out, a.expect)
    n = len(m["tcr"]["report_published"])
    print(f"{n} storms, {len(m['files'])} deck files, {sum(f['bytes'] for f in m['files']) / 1e6:.1f} MB in {out.relative_to(ROOT)}")
    print(f"Tropical Cyclone Reports already published: {sum(m['tcr']['report_published'].values())} of {n}")


if __name__ == "__main__":
    main()
