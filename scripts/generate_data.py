#!/usr/bin/env python
"""Generate synthetic transaction data and fraud corpus.

Usage:
    python scripts/generate_data.py --n-samples 500000 --seed 42
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.data.synthetic_generator import (
    TransactionDataGenerator,
    save_fraud_corpus,
)
from src.utils.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def main(n_samples: int, n_fraud_patterns: int, seed: int) -> None:
    Path("data/raw").mkdir(parents=True, exist_ok=True)

    logger.info("Generating %d synthetic transactions...", n_samples)
    gen = TransactionDataGenerator(seed=seed)
    df = gen.generate(n_samples=n_samples)
    out_path = "data/raw/transactions.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("Saved transactions → %s  (shape: %s)", out_path, df.shape)

    logger.info("Generating %d fraud pattern descriptions...", n_fraud_patterns)
    corpus = gen.generate_fraud_corpus(n_patterns=n_fraud_patterns)
    corpus_path = "data/fraud_patterns/fraud_descriptions.json"
    save_fraud_corpus(corpus, corpus_path)
    logger.info("Saved fraud corpus → %s  (%d patterns)", corpus_path, len(corpus))

    approval_rate = df["approved"].mean()
    logger.info("Approval rate: %.3f  |  Actions: %s", approval_rate, df["action"].value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=500_000)
    parser.add_argument("--n-fraud-patterns", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.n_samples, args.n_fraud_patterns, args.seed)
