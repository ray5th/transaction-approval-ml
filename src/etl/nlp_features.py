"""NLP feature extraction bridge between PySpark and src/nlp/ modules.

Uses pandas_udf (Arrow-backed, vectorized) for ~50-100x speedup over row-wise
Python UDFs. Each Spark executor loads its own copy of the model artifacts.

Two UDFs are registered:
    _embedding_udf    → ArrayType(FloatType())     — columns emb_0..emb_31
    _similarity_udf   → StructType with sim fields — max/mean/top-k fraud sim
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

try:
    import pandas as pd
    import pyspark.sql.functions as F
    from pyspark.sql import DataFrame, SparkSession
    from pyspark.sql.types import (
        ArrayType,
        DoubleType,
        FloatType,
        StructField,
        StructType,
    )

    _SPARK_AVAILABLE = True
except ImportError:
    _SPARK_AVAILABLE = False

from src.nlp.embedder import TransactionEmbedder
from src.nlp.fraud_similarity import FraudPatternIndex
from src.nlp.text_preprocessor import TextPreprocessor


def _require_spark() -> None:
    if not _SPARK_AVAILABLE:
        raise ImportError("Install PySpark: pip install 'prob-txn-optimizer[spark]'")


_SIM_SCHEMA = StructType(
    [
        StructField("max_fraud_sim", DoubleType(), True),
        StructField("mean_fraud_sim", DoubleType(), True),
        StructField("top_0_fraud_sim", DoubleType(), True),
        StructField("top_1_fraud_sim", DoubleType(), True),
        StructField("top_2_fraud_sim", DoubleType(), True),
        StructField("top_3_fraud_sim", DoubleType(), True),
        StructField("top_4_fraud_sim", DoubleType(), True),
    ]
) if _SPARK_AVAILABLE else None


class NLPFeatureTransformer:
    """Adds NLP-derived columns to a Spark DataFrame via vectorized pandas_udf.

    Usage:
        transformer = NLPFeatureTransformer.from_artifacts("artifacts/nlp")
        df = transformer.add_nlp_features(df)
    """

    EMB_COLS = [f"emb_{i}" for i in range(32)]
    SIM_COLS = [
        "max_fraud_sim", "mean_fraud_sim",
        "top_0_fraud_sim", "top_1_fraud_sim", "top_2_fraud_sim",
        "top_3_fraud_sim", "top_4_fraud_sim",
    ]

    def __init__(self, embedder: TransactionEmbedder, fraud_index: FraudPatternIndex):
        _require_spark()
        self.embedder = embedder
        self.fraud_index = fraud_index
        self.preprocessor = TextPreprocessor()
        self._emb_udf = self._build_embedding_udf()
        self._sim_udf = self._build_similarity_udf()

    def _build_embedding_udf(self):
        embedder = self.embedder
        preprocessor = self.preprocessor

        @F.pandas_udf(ArrayType(FloatType()))
        def _embedding_udf(merchant_names: pd.Series, descriptions: pd.Series) -> pd.Series:
            texts = [
                preprocessor.build_transaction_text(m, d)
                for m, d in zip(merchant_names, descriptions)
            ]
            vecs = embedder.encode_batch(texts)
            return pd.Series([row.tolist() for row in vecs])

        return _embedding_udf

    def _build_similarity_udf(self):
        fraud_index = self.fraud_index
        preprocessor = self.preprocessor

        @F.pandas_udf(_SIM_SCHEMA)
        def _similarity_udf(merchant_names: pd.Series, descriptions: pd.Series) -> pd.DataFrame:
            texts = [
                preprocessor.build_transaction_text(m, d)
                for m, d in zip(merchant_names, descriptions)
            ]
            return fraud_index.query_batch(texts)

        return _similarity_udf

    def add_nlp_features(self, df: DataFrame) -> DataFrame:
        """Append embedding columns (emb_0..31) and similarity columns to df."""
        # Embedding UDF → single array column, then explode to named columns
        df = df.withColumn(
            "_embeddings",
            self._emb_udf(F.col("merchant_name"), F.col("description")),
        )
        for i, col_name in enumerate(self.EMB_COLS):
            df = df.withColumn(col_name, F.col("_embeddings").getItem(i).cast(FloatType()))
        df = df.drop("_embeddings")

        # Similarity UDF → struct column, then expand fields
        df = df.withColumn(
            "_sim_struct",
            self._sim_udf(F.col("merchant_name"), F.col("description")),
        )
        for col_name in self.SIM_COLS:
            df = df.withColumn(col_name, F.col("_sim_struct").getField(col_name))
        df = df.drop("_sim_struct")

        return df

    @classmethod
    def from_artifacts(cls, artifacts_dir: str) -> "NLPFeatureTransformer":
        embedder = TransactionEmbedder.load(artifacts_dir)
        fraud_index = FraudPatternIndex.load(artifacts_dir, embedder)
        return cls(embedder=embedder, fraud_index=fraud_index)

    @classmethod
    def fit_and_save(
        cls,
        texts: List[str],
        fraud_descriptions: List[str],
        output_dir: str,
        nlp_config: Optional[dict] = None,
    ) -> float:
        """Fit PCA + build fraud index on training corpus. Returns explained variance ratio."""
        config = nlp_config or {}
        embedder = TransactionEmbedder(
            model_name=config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
            pca_components=config.get("pca_components", 32),
            device=config.get("device", "cpu"),
        )
        explained = embedder.fit_pca(texts, batch_size=config.get("batch_size", 256))
        fraud_index = FraudPatternIndex(embedder=embedder, top_k=config.get("similarity_top_k", 5))
        fraud_index.build(fraud_descriptions, batch_size=config.get("batch_size", 256))
        embedder.save(output_dir)
        fraud_index.save(output_dir)
        return explained
