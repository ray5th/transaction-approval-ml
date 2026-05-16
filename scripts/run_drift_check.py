#!/usr/bin/env python
"""Run drift detection: PSI + JSD between reference (training) and current features.

Usage:
    python scripts/run_drift_check.py [--current-path path/to/features.parquet]
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.monitoring.drift_reporter import DriftReporter
from src.utils.config_loader import load_config
from src.utils.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def main(current_path: str | None) -> None:
    pipeline_cfg = load_config("configs/pipeline_config.yaml")
    features_path = pipeline_cfg["paths"]["processed_data"]

    logger.info("Loading reference features from %s", features_path)
    reference = pd.read_parquet(features_path)

    if current_path:
        logger.info("Loading current features from %s", current_path)
        current = pd.read_parquet(current_path)
    else:
        logger.info("No current path provided — simulating drift with random noise on reference")
        current = reference.copy()
        numeric_cols = current.select_dtypes("number").columns
        current[numeric_cols] += current[numeric_cols].std() * 0.3 * (
            pd.DataFrame(
                __import__("numpy").random.randn(*current[numeric_cols].shape),
                columns=numeric_cols,
            )
        )

    reporter = DriftReporter(reference_features=reference)
    report = reporter.report(current)

    print("\n" + report.summary())
    if report.alerting_columns:
        logger.warning("DRIFT ALERT on: %s", ", ".join(report.alerting_columns))
    else:
        logger.info("All features stable.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-path", default=None)
    args = parser.parse_args()
    main(args.current_path)
