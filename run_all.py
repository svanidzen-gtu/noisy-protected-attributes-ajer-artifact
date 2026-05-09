"""Run the full reproducible research pipeline."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path("figures/.mplconfig")).resolve()))

from src.data import load_or_create_processed_data
from src.experiments import default_config, run_experiments
from src.plotting import generate_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fairness robustness experiments.")
    parser.add_argument("--fast", action="store_true", help="Run a short smoke experiment.")
    parser.add_argument("--force-data", action="store_true", help="Reload and clean the Adult dataset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for directory in ["data/raw", "data/processed", "results", "figures"]:
        Path(directory).mkdir(parents=True, exist_ok=True)

    bundle = load_or_create_processed_data(force_reload=args.force_data)
    config = default_config(fast=args.fast)
    raw, summary = run_experiments(bundle.frame, config=config, dataset_metadata=bundle.metadata)
    logging.info("Saved %s raw metric rows and %s summary rows", len(raw), len(summary))
    generate_plots()
    logging.info("Generated figures in figures/")


if __name__ == "__main__":
    main()
