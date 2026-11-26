"""Keep Windows awake for the duration of a long scoring run.

Stage 4 takes hours. On a laptop the machine goes to sleep when idle and the
scorer simply freezes -- the process stays alive, consumes no CPU, and makes no
progress, which is easy to mistake for "running slowly".

This helper asks Windows to keep the *system* awake (the display may still
sleep) using ``SetThreadExecutionState``. That is a per-process, in-memory
request, not a change to the user's power plan: it lasts exactly as long as this
process does, and Windows drops it automatically if the process dies. Nothing
persists after it exits.

    python scripts/keep_awake.py --until-calls 2397

Stop it at any time with Ctrl+C, or let it exit on its own when the target is
reached.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import path_for  # noqa: E402
from ecsa.utils import get_logger  # noqa: E402

logger = get_logger("ecsa.keepawake")

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_state(flags: int) -> bool:
    if sys.platform != "win32":
        logger.warning("keep-awake is a Windows-only helper; nothing to do")
        return False
    ok = ctypes.windll.kernel32.SetThreadExecutionState(flags)
    return bool(ok)


def scored_calls() -> int:
    p = path_for("data_interim") / "finbert_scores.parquet"
    if not p.exists():
        return 0
    try:
        import pandas as pd

        return len(pd.read_parquet(p, columns=["call_id"]))
    except Exception:
        return -1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--until-calls", type=int, default=None,
                    help="Release once this many calls have been scored.")
    ap.add_argument("--max-hours", type=float, default=14.0,
                    help="Hard stop, so the machine cannot be held awake forever.")
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args(argv)

    if not set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        logger.error("SetThreadExecutionState failed; the machine may still sleep")
        return 1
    logger.info("system sleep suppressed (display may still sleep); "
                "target=%s calls, max %.1fh", args.until_calls, args.max_hours)

    t0 = time.time()
    last = -1
    try:
        while True:
            n = scored_calls()
            if n != last:
                logger.info("keep-awake: %d calls scored", n)
                last = n
            if args.until_calls and n >= args.until_calls:
                logger.info("target reached (%d calls); releasing", n)
                break
            if (time.time() - t0) / 3600 >= args.max_hours:
                logger.warning("max-hours reached; releasing")
                break
            time.sleep(args.poll)
    except KeyboardInterrupt:
        logger.info("interrupted; releasing")
    finally:
        # Drop the request. Windows also drops it automatically on exit, but
        # being explicit means the state is never left set by accident.
        set_state(ES_CONTINUOUS)
        logger.info("normal sleep behaviour restored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
