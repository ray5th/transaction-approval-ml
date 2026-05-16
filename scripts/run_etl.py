#!/usr/bin/env python
"""Run PySpark ETL pipeline: raw transactions → feature-engineered Parquet.

Usage:
    python scripts/run_etl.py
"""
from __future__ import annotations

import logging

from src.etl.pipeline import ETLPipeline
from src.utils.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("Starting ETL pipeline...")
    pipeline = ETLPipeline()
    pipeline.run()
    logger.info("ETL pipeline complete.")


if __name__ == "__main__":
    main()
