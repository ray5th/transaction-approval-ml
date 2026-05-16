"""MLflow experiment and run helpers."""
from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, Optional


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


@contextmanager
def mlflow_run(
    experiment_name: str,
    run_name: Optional[str] = None,
    tags: Optional[Dict[str, Any]] = None,
    tracking_uri: Optional[str] = None,
) -> Generator:
    """Context manager that starts an MLflow run, auto-tags with git SHA."""
    try:
        import mlflow
    except ImportError:
        raise ImportError("Install MLflow: pip install 'prob-txn-optimizer[mlops]'")

    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    all_tags = {"git_sha": _git_sha(), **(tags or {})}

    with mlflow.start_run(run_name=run_name, tags=all_tags) as run:
        # Log entire configs directory as artifacts
        cfg_dir = Path("configs")
        if cfg_dir.exists():
            mlflow.log_artifacts(str(cfg_dir), artifact_path="configs")
        yield run


def log_feature_importance(importance: Dict[str, float], top_n: int = 20) -> None:
    import mlflow
    top = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    for feat, score in top:
        mlflow.log_metric(f"importance_{feat}", score)


def register_model(model_uri: str, name: str) -> None:
    import mlflow
    mlflow.register_model(model_uri=model_uri, name=name)
