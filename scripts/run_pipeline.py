#!/usr/bin/env python3
"""Run the full ESSA rating pipeline end-to-end.

Steps executed in order:
  1. Extraction   (run_extraction.py)
  2. Validation   (run_validation.py)
  3. Features     (run_features.py)
  4. Classifier   (run_classifier.py)
  5. Holdout eval (run_classifier.py --holdout)

All stdout/stderr is mirrored to both the terminal and
  outputs/output_<mmddyyyy>.log

Usage:
    python scripts/run_pipeline.py [--tiers tier1 tier2 tier3 tier4]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "outputs"


class _Tee:
    """Write to multiple streams simultaneously."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data: str) -> int:
        for s in self._streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self):
        for s in self._streams:
            s.flush()

    def fileno(self):
        return self._streams[0].fileno()


def _run(label: str, cmd: list[str]) -> None:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"\n[ERROR] '{label}' exited with code {result.returncode}. Aborting pipeline.")
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full ESSA rating pipeline")
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=["tier1", "tier2", "tier3", "tier4"],
        default=["tier1", "tier2", "tier3", "tier4"],
        help="Tiers to process in extraction and validation steps",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / f"output_{datetime.now().strftime('%m%d%Y')}.log"

    log_file = open(log_path, "a", encoding="utf-8")
    tee_out = _Tee(sys.__stdout__, log_file)
    tee_err = _Tee(sys.__stderr__, log_file)
    sys.stdout = tee_out  # type: ignore[assignment]
    sys.stderr = tee_err  # type: ignore[assignment]

    try:
        started = datetime.now()
        print(f"Pipeline started at {started.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Log: {log_path}")

        python = sys.executable
        scripts = ROOT / "scripts"
        tier_args = ["--tiers"] + args.tiers

        # _run("Step 1 — Extraction", [python, str(scripts / "run_extraction.py")] + tier_args)
        # _run("Step 2 — Validation", [python, str(scripts / "run_validation.py")] + tier_args)
        _run("Step 3 — Features",   [python, str(scripts / "run_features.py")])
        _run("Step 4 — Classifier", [python, str(scripts / "run_classifier.py")])
        _run("Step 5 — Holdout",    [python, str(scripts / "run_classifier.py"), "--holdout"])

        elapsed = datetime.now() - started
        print(f"\nPipeline completed in {elapsed}.")
        print(f"Log written to {log_path}")
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        log_file.close()


if __name__ == "__main__":
    main()
