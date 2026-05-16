"""SparkSession factory with config from pipeline_config.yaml."""
from __future__ import annotations

from typing import Dict, Optional

try:
    from pyspark.sql import SparkSession

    def get_spark_session(
        app_name: Optional[str] = None,
        master: Optional[str] = None,
        config_overrides: Optional[Dict[str, str]] = None,
    ) -> SparkSession:
        from src.utils.config_loader import load_config
        cfg = load_config("configs/pipeline_config.yaml")["spark"]

        builder = (
            SparkSession.builder
            .appName(app_name or cfg.get("app_name", "prob-txn-optimizer"))
            .master(master or cfg.get("master", "local[*]"))
            .config("spark.executor.memory", cfg.get("executor_memory", "4g"))
            .config("spark.driver.memory", cfg.get("driver_memory", "4g"))
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        )

        for k, v in (config_overrides or {}).items():
            builder = builder.config(k, v)

        return builder.getOrCreate()

except ImportError:
    def get_spark_session(*args, **kwargs):  # type: ignore[misc]
        raise ImportError("Install PySpark: pip install 'prob-txn-optimizer[spark]'")
