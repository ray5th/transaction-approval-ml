"""End-to-end ETL pipeline: raw transactions → feature-engineered Parquet."""
from __future__ import annotations

import logging

from src.etl.feature_engineering import StructuredFeatureTransformer
from src.etl.feature_store import load_features, save_features
from src.etl.spark_session import get_spark_session
from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)


class ETLPipeline:
    def __init__(self, config_path: str = "configs/pipeline_config.yaml"):
        self.config = load_config(config_path)
        self.spark = get_spark_session()

    def run(
        self,
        input_path: str | None = None,
        output_path: str | None = None,
    ) -> None:
        cfg = self.config
        input_path = input_path or cfg["paths"]["raw_data"]
        output_path = output_path or cfg["paths"]["processed_data"]
        nlp_artifacts = cfg["paths"].get("nlp_artifacts", "artifacts/nlp")
        use_nlp = cfg["feature_toggles"].get("use_nlp_features", True)

        logger.info("Loading raw data from %s", input_path)
        df = load_features(self.spark, input_path)

        logger.info("Running structured feature engineering")
        structured_transformer = StructuredFeatureTransformer(cfg.get("windows", {}))
        df = structured_transformer.transform(df)

        if use_nlp:
            logger.info("Running NLP feature extraction via pandas_udf")
            from src.etl.nlp_features import NLPFeatureTransformer
            nlp_transformer = NLPFeatureTransformer.from_artifacts(nlp_artifacts)
            df = nlp_transformer.add_nlp_features(df)

        logger.info("Saving features to %s", output_path)
        save_features(df, output_path)
        logger.info("ETL pipeline complete")
