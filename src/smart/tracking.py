"""Connexion à MLflow, hébergé par Databricks : suivi des expériences et Model Registry.

`python -m smart.tracking` vérifie la connexion.
"""

import logging
import os
import socket
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import mlflow
from mlflow.exceptions import MlflowException

from smart.config import Settings, load_settings

logger = logging.getLogger(__name__)


def configure_mlflow(settings: Settings) -> None:
    """Relie MLflow à l'espace Databricks du projet.

    Les accès passent par l'environnement, où MLflow et Ultralytics les lisent.

    Args:
        settings: Réglages du projet.

    Raises:
        ValueError: Si l'adresse ou le token manque, ou si l'adresse est invalide.
    """
    if not settings.databricks_host or not settings.databricks_token:
        raise ValueError("indiquer DATABRICKS_HOST et DATABRICKS_TOKEN dans .env")
    url = urlsplit(settings.databricks_host)
    if url.scheme != "https" or not url.hostname:
        raise ValueError("DATABRICKS_HOST doit commencer par https://")
    # L'adresse copiée du navigateur contient souvent un chemin et des paramètres en trop.
    os.environ["DATABRICKS_HOST"] = f"https://{url.hostname}"
    os.environ["DATABRICKS_TOKEN"] = settings.databricks_token
    os.environ["MLFLOW_EXPERIMENT_NAME"] = settings.mlflow_experiment
    # Envoie les modèles par l'API Files : le token n'a pas besoin du scope `all-apis`.
    os.environ["MLFLOW_USE_DATABRICKS_SDK_MODEL_ARTIFACTS_REPO_FOR_UC"] = "true"
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")


def check_tracking(experiment: str) -> None:
    """Vérifie qu'un run peut être écrit, relu, puis supprimé.

    Args:
        experiment: Nom de l'expérience MLflow, créée si besoin.

    Raises:
        RuntimeError: Si les données relues ne sont pas celles écrites.
    """
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="test-connexion") as run:
        run_id = run.info.run_id
        mlflow.log_metric("test", 1.0)
        mlflow.log_text("ok", "test.txt")
    try:
        metrics = mlflow.get_run(run_id).data.metrics
        with tempfile.TemporaryDirectory() as folder:
            file = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="test.txt", dst_path=folder
            )
            content = Path(file).read_text(encoding="utf-8")
        if metrics != {"test": 1.0} or content != "ok":
            raise RuntimeError("les données relues sont différentes de celles écrites")
    finally:
        mlflow.delete_run(run_id)


def main() -> int:
    """Vérifie la connexion à MLflow.

    Returns:
        Le code de sortie : 0 en cas de succès, 1 sinon.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        settings = load_settings()
        configure_mlflow(settings)
        # Sans ce contrôle, MLflow réessaie longtemps sur une adresse mal recopiée.
        socket.getaddrinfo(urlsplit(os.environ["DATABRICKS_HOST"]).hostname, 443)
        check_tracking(settings.mlflow_experiment)
    except socket.gaierror:
        logger.error("MLflow inaccessible : vérifier DATABRICKS_HOST et la connexion Internet")
        return 1
    except (MlflowException, OSError, RuntimeError, ValueError) as error:
        logger.error("MLflow inaccessible : %s", error)
        return 1
    logger.info("MLflow est prêt : expérience %s", settings.mlflow_experiment)
    return 0


if __name__ == "__main__":
    sys.exit(main())
