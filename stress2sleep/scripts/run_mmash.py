"""E13 MMASH sanity check (exploratory, between-person; pre-specified in NEXT_STEPS.md).

    python scripts/run_mmash.py --path "C:/path/to/DataPaper"      # folder containing user_1 ... user_22
    (or set S2S_MMASH_DIR, or put the data in data/raw/mmash)

Writes only new files: results/mmash/E13_participants.csv, E13_correlations.csv, E13_summary.md, meta.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config, mmash, mmash_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None, help="folder that contains user_1 ... user_22")
    args = ap.parse_args()
    root = Path(args.path) if args.path else config.MMASH_DIR
    if not root.exists():
        raise SystemExit(f"MMASH folder not found: {root}. Pass --path or set S2S_MMASH_DIR.")
    out = config.RESULTS_DIR / "mmash"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    table = mmash.build_table(root)
    res = mmash.run_e13(table, n_boot=mmash.N_BOOT)
    res["all_users"].round(5).to_csv(out / "E13_participants.csv", index=False)
    res["correlations"].round(5).to_csv(out / "E13_correlations.csv", index=False)
    text = mmash_report.e13_summary(res, str(root))
    (out / "E13_summary.md").write_text(text, encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"label": mmash_report.LABEL, "data_path": str(root),
                                               "n_users": res["n_users"], "n_with_night": res["n_with_night"],
                                               "verdict": res["verdict"], "n_boot": mmash.N_BOOT, "seed": mmash.SEED,
                                               "runtime_sec": round(time.time() - t0, 1)}, indent=2))
    print(text)


if __name__ == "__main__":
    main()
