"""Run the entire study end to end.

    python run_all.py                # every stage, skipping cached artefacts
    python run_all.py --from 5       # re-run the econometrics only
    python run_all.py --only 4       # just re-score with FinBERT
    python run_all.py --smoke        # a fast end-to-end check on 40 calls

Stage 4 (FinBERT scoring) dominates the runtime; it checkpoints every 50 calls
and resumes automatically, so it is safe to interrupt.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = [
    (1, "01_collect_transcripts.py", "Collect and parse earnings-call transcripts"),
    (2, "02_collect_prices.py", "Download prices, market proxy and Fama-French factors"),
    (3, "03_score_lm.py", "Score tone with the Loughran-McDonald dictionary"),
    (4, "04_score_finbert.py", "Score tone with FinBERT (slow)"),
    (5, "05_event_study.py", "Align events and compute abnormal returns"),
    (6, "06_analysis.py", "Sorts, regressions and the horse race"),
    (7, "07_figures.py", "Publication figures"),
    (8, "08_qualitative.py", "Sentence-level FinBERT vs dictionary comparison"),
    (9, "09_report.py", "Assemble the written report"),
    (10, "10_pdf.py", "Render the report to a print-ready PDF"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--to", dest="end", type=int, default=10)
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny end-to-end run (40 calls) to verify the plumbing.")
    args = ap.parse_args()

    if args.only:
        args.start = args.end = args.only

    env = os.environ.copy()
    if args.smoke:
        # Isolate every artefact directory so a smoke run cannot clobber a real
        # one; results land in data__smoke/ and outputs__smoke/.
        env["ECSA_RUN_TAG"] = "smoke"
        print("smoke mode: artefacts are written to *__smoke/ directories")

    t_all = time.perf_counter()
    for num, script, desc in STAGES:
        if not (args.start <= num <= args.end):
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / script)]
        if args.smoke and num == 1:
            cmd += ["--limit-tickers", "5"]
        if args.smoke and num in (3, 4):
            cmd += ["--limit", "40"]
        if args.smoke and num == 8:
            cmd += ["--n-sentences", "200"]

        print(f"\n{'='*78}\n[stage {num}] {desc}\n{'='*78}", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=ROOT, env=env)
        if r.returncode != 0:
            print(f"\n!! stage {num} ({script}) failed with code {r.returncode}")
            return r.returncode
        print(f"[stage {num}] done in {time.perf_counter()-t0:.1f}s", flush=True)

    print(f"\nAll requested stages completed in {(time.perf_counter()-t_all)/60:.1f} min.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
