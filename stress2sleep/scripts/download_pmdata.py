"""Download ONLY the PMData files this project needs (2 per participant).

    python scripts/download_pmdata.py                 # all 16 participants
    python scripts/download_pmdata.py --participants 1 2 3

Source: the Hugging Face mirror of PMData (aai530-group6/pmdata). The full
dataset is about 3.25 GB because of minute-level heart-rate files; we skip
all of that and fetch only

    pXX/pmsys/wellness.csv     (daily stress, mood, fatigue, soreness, readiness)
    pXX/fitbit/sleep.json      (nightly sleep logs: minutesAsleep, timeInBed, ...)

If the mirror is unreachable, download the same files by hand from
https://datasets.simula.no/pmdata (official) and keep this folder layout:
    data/raw/pmdata/p01/pmsys/wellness.csv
    data/raw/pmdata/p01/fitbit/sleep.json
"""
from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402

BASE = "https://huggingface.co/datasets/aai530-group6/pmdata/resolve/main"
FILES = ["pmsys/wellness.csv", "fitbit/sleep.json"]


def fetch(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as fh:
        while chunk := r.read(1 << 16):
            fh.write(chunk)
    tmp.replace(dest)
    return dest.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="*", type=int, default=list(range(1, 17)))
    ap.add_argument("--out", default=str(config.RAW_PMDATA_DIR))
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()
    out = Path(args.out)
    total, failed = 0, []
    for p in args.participants:
        pid = f"p{p:02d}"
        for rel in FILES:
            dest = out / pid / rel
            if dest.exists() and not args.force:
                total += dest.stat().st_size
                print(f"  exists  {pid}/{rel}  ({dest.stat().st_size / 1024:.0f} KB)")
                continue
            try:
                size = fetch(f"{BASE}/{pid}/{rel}", dest)
                total += size
                print(f"  ok      {pid}/{rel}  ({size / 1024:.0f} KB)")
            except (urllib.error.URLError, TimeoutError) as e:
                failed.append(f"{pid}/{rel}")
                print(f"  FAILED  {pid}/{rel}: {e}")
    print(f"\nTotal on disk: {total / 1024 / 1024:.1f} MB in {out}")
    if failed:
        print(f"{len(failed)} file(s) failed: {failed}\nRe-run the script, or download them by hand (see docstring).")
        sys.exit(1)


if __name__ == "__main__":
    main()
