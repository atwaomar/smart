"""Configuration du projet, lue dans l'environnement puis dans le fichier `.env`."""

from dataclasses import dataclass, field
from pathlib import Path

from decouple import config

DEFAULT_EXPERIMENT = "/Shared/smart"


@dataclass(frozen=True)
class Settings:
    """Réglages du projet.

    Attributes:
        dataset: Identifiant du dataset, au format `proprietaire/nom`.
        dataset_version: Version figée du dataset, ou `None` pour son état actuel.
        data_dir: Dossier où sont rangées les données.
        api_key: Clé d'API Ultralytics, masquée à l'affichage.
        seed: Graine des tirages aléatoires.
        databricks_host: Adresse de l'espace Databricks.
        databricks_token: Token Databricks, masqué à l'affichage.
        mlflow_experiment: Nom de l'expérience MLflow.
    """

    dataset: str | None
    dataset_version: int | None
    data_dir: Path
    api_key: str | None = field(repr=False)
    seed: int = 42
    databricks_host: str | None = None
    databricks_token: str | None = field(default=None, repr=False)
    mlflow_experiment: str = DEFAULT_EXPERIMENT


def load_settings() -> Settings:
    """Charge les réglages.

    Returns:
        Les réglages, où une valeur vide est remplacée par `None`.

    Raises:
        ValueError: Si la version du dataset ou la graine n'est pas un entier.
    """
    version = config("SMART_DATASET_VERSION", default="")
    return Settings(
        dataset=config("SMART_DATASET", default="") or None,
        dataset_version=int(version) if version else None,
        data_dir=Path(config("SMART_DATA_DIR", default="data")),
        api_key=config("ULTRALYTICS_API_KEY", default="") or None,
        seed=int(config("SMART_SEED", default="") or 42),
        databricks_host=config("DATABRICKS_HOST", default="") or None,
        databricks_token=config("DATABRICKS_TOKEN", default="") or None,
        mlflow_experiment=config("MLFLOW_EXPERIMENT_NAME", default="") or DEFAULT_EXPERIMENT,
    )
