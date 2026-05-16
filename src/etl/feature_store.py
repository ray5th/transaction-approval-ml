"""Parquet-based feature store read/write helpers."""
from __future__ import annotations

from pathlib import Path


def save_features(df, output_path: str, mode: str = "overwrite") -> None:
    """Write Spark DataFrame to Parquet."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.write.mode(mode).parquet(output_path)


def load_features(spark, input_path: str):
    """Read Parquet feature table into a Spark DataFrame."""
    return spark.read.parquet(input_path)


def save_pandas(df, output_path: str) -> None:
    import pandas as pd
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)


def load_pandas(input_path: str):
    import pandas as pd
    return pd.read_parquet(input_path)
