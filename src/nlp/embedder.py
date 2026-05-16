"""Transaction text encoder: sentence-transformers + IncrementalPCA.

Pipeline:
    raw text
    → TextPreprocessor.clean()
    → SentenceTransformer("all-MiniLM-L6-v2")   [384-dim, L2-normalized]
    → IncrementalPCA(n_components=32)             [~85% variance retained]
    → float32 numpy array ready for XGBoost
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.decomposition import IncrementalPCA

try:
    import joblib
    from sentence_transformers import SentenceTransformer
    _DEPS_AVAILABLE = True
except ImportError:
    _DEPS_AVAILABLE = False

from src.nlp.text_preprocessor import TextPreprocessor


class TransactionEmbedder:
    """Encodes transaction text into compact dense vectors for downstream ML.

    Uses IncrementalPCA (not PCA) so fitting can process the training corpus
    in batches without materializing the full 384-dim × N matrix in memory.
    At 500k transactions this avoids ~768 MB peak RAM vs. ~50 MB batch RAM.
    """

    EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 output dimension

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        pca_components: int = 32,
        device: str = "cpu",
    ):
        if not _DEPS_AVAILABLE:
            raise ImportError("Install extras: pip install 'prob-txn-optimizer[nlp]'")
        self.model_name = model_name
        self.pca_components = pca_components
        self.device = device
        self._model: Optional[SentenceTransformer] = None
        self.pca = IncrementalPCA(n_components=pca_components)
        self._pca_fitted = False
        self.preprocessor = TextPreprocessor()

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _encode_raw(self, texts: List[str], batch_size: int = 256) -> np.ndarray:
        """Encode texts → (N, 384) L2-normalized float32 array."""
        cleaned = self.preprocessor.clean_batch(texts)
        vecs = self.model.encode(
            cleaned,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)

    def fit_pca(self, texts: List[str], batch_size: int = 256) -> float:
        """Fit IncrementalPCA over the full corpus in streaming batches.

        Returns explained variance ratio sum (logged to MLflow by the caller).
        """
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vecs = self._encode_raw(batch, batch_size=batch_size)
            self.pca.partial_fit(vecs)
        self._pca_fitted = True
        return float(self.pca.explained_variance_ratio_.sum())

    def encode_batch(self, texts: List[str], batch_size: int = 256) -> np.ndarray:
        """Encode + PCA-reduce → (N, pca_components) float32 array."""
        if not self._pca_fitted:
            raise RuntimeError("Call fit_pca() before encode_batch().")
        vecs = self._encode_raw(texts, batch_size=batch_size)
        return self.pca.transform(vecs).astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """Serving-time single-text encoding (~2–5 ms CPU). Returns (pca_components,)."""
        return self.encode_batch([text])[0]

    def save(self, directory: str) -> None:
        """Persist PCA state and config to directory/."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pca, path / "pca.joblib")
        config = {
            "model_name": self.model_name,
            "pca_components": self.pca_components,
            "device": self.device,
            "pca_fitted": self._pca_fitted,
        }
        with open(path / "embedder_config.json", "w") as f:
            json.dump(config, f)

    @classmethod
    def load(cls, directory: str) -> "TransactionEmbedder":
        """Reconstruct from saved artifacts. The sentence-transformer model is
        downloaded on first use (cached by HuggingFace locally)."""
        path = Path(directory)
        with open(path / "embedder_config.json") as f:
            config = json.load(f)
        embedder = cls(
            model_name=config["model_name"],
            pca_components=config["pca_components"],
            device=config["device"],
        )
        embedder.pca = joblib.load(path / "pca.joblib")
        embedder._pca_fitted = config["pca_fitted"]
        return embedder
