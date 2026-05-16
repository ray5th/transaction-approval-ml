"""Drift reporter: computes PSI and JSD for all feature columns and logs to MLflow."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.monitoring.jsd import jensen_shannon_divergence, jsd_label
from src.monitoring.psi import population_stability_index, psi_label

logger = logging.getLogger(__name__)

NLP_EMB_COLS = [f"emb_{i}" for i in range(32)]
NLP_SIM_COLS = [
    "max_fraud_sim", "mean_fraud_sim",
    "top_0_fraud_sim", "top_1_fraud_sim", "top_2_fraud_sim",
    "top_3_fraud_sim", "top_4_fraud_sim",
]


@dataclass
class ColumnDriftResult:
    column: str
    psi: float
    jsd: float
    psi_label: str
    jsd_label: str
    is_nlp_feature: bool


@dataclass
class DriftReport:
    results: List[ColumnDriftResult] = field(default_factory=list)

    @property
    def alerting_columns(self) -> List[str]:
        return [r.column for r in self.results if r.psi_label == "alert" or r.jsd_label == "alert"]

    def summary(self) -> str:
        lines = [
            f"{'Column':<35} {'PSI':>8} {'PSI Status':>12} {'JSD':>8} {'JSD Status':>12} {'NLP':>5}",
            "-" * 82,
        ]
        for r in sorted(self.results, key=lambda x: x.psi, reverse=True):
            lines.append(
                f"{r.column:<35} {r.psi:>8.4f} {r.psi_label:>12} "
                f"{r.jsd:>8.4f} {r.jsd_label:>12} {'yes' if r.is_nlp_feature else 'no':>5}"
            )
        if self.alerting_columns:
            lines.append(f"\nALERT columns: {', '.join(self.alerting_columns)}")
        return "\n".join(lines)


class DriftReporter:
    """Computes PSI + JSD per feature column between reference and current data."""

    def __init__(
        self,
        reference_features: pd.DataFrame,
        mlflow_run_id: Optional[str] = None,
    ):
        self.reference = reference_features
        self.mlflow_run_id = mlflow_run_id
        self._nlp_cols = set(NLP_EMB_COLS + NLP_SIM_COLS)

    def report(self, current_features: pd.DataFrame) -> DriftReport:
        numeric_cols = [
            c for c in self.reference.columns
            if c in current_features.columns
            and pd.api.types.is_numeric_dtype(self.reference[c])
        ]

        results: List[ColumnDriftResult] = []
        for col in numeric_cols:
            ref = self.reference[col].dropna().values.astype(float)
            cur = current_features[col].dropna().values.astype(float)
            if len(ref) < 10 or len(cur) < 10:
                continue
            try:
                psi = population_stability_index(ref, cur)
                jsd = jensen_shannon_divergence(ref, cur)
                results.append(
                    ColumnDriftResult(
                        column=col,
                        psi=psi,
                        jsd=jsd,
                        psi_label=psi_label(psi),
                        jsd_label=jsd_label(jsd),
                        is_nlp_feature=col in self._nlp_cols,
                    )
                )
            except Exception as exc:
                logger.warning("Drift computation failed for column %s: %s", col, exc)

        report = DriftReport(results=results)
        if self.mlflow_run_id:
            self._log_to_mlflow(report)
        return report

    def _log_to_mlflow(self, report: DriftReport) -> None:
        try:
            import mlflow
            with mlflow.start_run(run_id=self.mlflow_run_id):
                metrics = {}
                for r in report.results:
                    metrics[f"drift_psi_{r.column}"] = r.psi
                    metrics[f"drift_jsd_{r.column}"] = r.jsd
                mlflow.log_metrics(metrics)
        except Exception as exc:
            logger.warning("MLflow drift logging failed: %s", exc)
