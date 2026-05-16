#!/usr/bin/env python
"""Fit NLP artifacts (TransactionEmbedder PCA + FraudPatternIndex) on training data.

Must be run before run_etl.py when use_nlp_features=true.

Usage:
    python scripts/fit_nlp_artifacts.py
"""
from __future__ import annotations

import logging

import pandas as pd

from src.data.synthetic_generator import load_fraud_corpus
from src.etl.nlp_features import NLPFeatureTransformer
from src.utils.config_loader import load_config
from src.utils.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config("configs/pipeline_config.yaml")
    nlp_cfg = load_config("configs/nlp_config.yaml")

    logger.info("Loading transaction data for PCA fitting...")
    df = pd.read_parquet(cfg["paths"]["raw_data"])

    texts = (df["merchant_name"] + " [SEP] " + df["description"].fillna("")).tolist()
    fraud_descriptions = load_fraud_corpus(nlp_cfg["fraud_pattern_path"])

    output_dir = cfg["paths"]["nlp_artifacts"]
    logger.info("Fitting NLP artifacts → %s", output_dir)

    explained = NLPFeatureTransformer.fit_and_save(
        texts=texts,
        fraud_descriptions=fraud_descriptions,
        output_dir=output_dir,
        nlp_config=nlp_cfg,
    )
    logger.info("PCA explained variance ratio: %.4f", explained)
    logger.info("NLP artifact fitting complete.")


if __name__ == "__main__":
    main()
