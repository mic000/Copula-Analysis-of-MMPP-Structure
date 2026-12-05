"""Command-line entry point for the MMPP paper experiments."""

import argparse
from pathlib import Path
from typing import Optional

from mmpp.experiments import ROOT, run_experiments


def main(argv: Optional[list[str]] = None):
    """Parse command-line options and run the experiment suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--bellcore-path", type=Path, default=ROOT / "data" / "bc_paug89_counts.csv")
    parser.add_argument("--a-hat", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--demo-slots", type=int, default=20000)
    parser.add_argument("--aggregate-slots", type=int, default=7200)
    rows = run_experiments(**vars(parser.parse_args(argv)))
    print(f"Saved 11 figures and {len(rows)} metric rows.")


if __name__ == "__main__":
    main()
