"""Fraud pattern similarity index using dense embedding cosine similarity.

Maintains a (N_patterns, pca_components) float32 index matrix of known-fraud
descriptions. At query time, cosine similarity is computed as a single matrix
multiply because both sides are L2-normalized:

    similarities = query_vec @ index_matrix.T   →  shape (N_patterns,)

Three features are produced per transaction:
    max_fraud_sim    — nearest fraud pattern (specific match signal)
    mean_fraud_sim   — global fraud-space proximity
    top_k_fraud_sim  — distribution of top-k scores (XGBoost exploits shape)

For production scale (>100k patterns), replace numpy matmul with FAISS or Annoy
for approximate nearest-neighbor search in O(log N) instead of O(N).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.nlp.embedder import TransactionEmbedder


class FraudPatternIndex:
    """Embedding index of known-fraud descriptions for similarity scoring."""

    def __init__(self, embedder: TransactionEmbedder, top_k: int = 5):
        self.embedder = embedder
        self.top_k = top_k
        self._index: np.ndarray = np.empty((0, embedder.pca_components), dtype=np.float32)
        self._raw_texts: List[str] = []

    def build(self, fraud_descriptions: List[str], batch_size: int = 256) -> None:
        """Encode fraud corpus → build L2-normalized index matrix."""
        vecs = self.embedder.encode_batch(fraud_descriptions, batch_size=batch_size)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._index = (vecs / norms).astype(np.float32)
        self._raw_texts = list(fraud_descriptions)

    def query(self, text: str) -> Dict[str, float]:
        """Compute similarity features for a single transaction text."""
        vec = self.embedder.encode_single(text)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        sims = self._index @ vec  # (N_patterns,)
        sorted_sims = np.sort(sims)[::-1]
        result: Dict[str, float] = {
            "max_fraud_sim": float(sims.max()),
            "mean_fraud_sim": float(sims.mean()),
        }
        for i in range(self.top_k):
            result[f"top_{i}_fraud_sim"] = float(sorted_sims[i]) if i < len(sorted_sims) else 0.0
        return result

    def query_batch(self, texts: List[str]) -> pd.DataFrame:
        """Vectorized batch query — one matmul for the entire batch.

        Returns DataFrame with columns: max_fraud_sim, mean_fraud_sim,
        top_0_fraud_sim .. top_{k-1}_fraud_sim.

        Used inside the Spark pandas_udf for partition-level encoding.
        """
        vecs = self.embedder.encode_batch(texts)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vecs = vecs / norms

        # (N_batch, pca_components) @ (pca_components, N_patterns) → (N_batch, N_patterns)
        sims = vecs @ self._index.T

        records = []
        top_k_sims = np.sort(sims, axis=1)[:, ::-1][:, : self.top_k]

        for i in range(len(texts)):
            row: Dict[str, float] = {
                "max_fraud_sim": float(sims[i].max()),
                "mean_fraud_sim": float(sims[i].mean()),
            }
            for k in range(self.top_k):
                row[f"top_{k}_fraud_sim"] = float(top_k_sims[i, k])
            records.append(row)

        return pd.DataFrame(records)

    def save(self, directory: str) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "fraud_index.npy", self._index)
        with open(path / "fraud_texts.json", "w") as f:
            json.dump(self._raw_texts, f)
        with open(path / "fraud_index_config.json", "w") as f:
            json.dump({"top_k": self.top_k}, f)

    @classmethod
    def load(cls, directory: str, embedder: TransactionEmbedder) -> "FraudPatternIndex":
        path = Path(directory)
        with open(path / "fraud_index_config.json") as f:
            config = json.load(f)
        index = cls(embedder=embedder, top_k=config["top_k"])
        index._index = np.load(path / "fraud_index.npy")
        with open(path / "fraud_texts.json") as f:
            index._raw_texts = json.load(f)
        return index
