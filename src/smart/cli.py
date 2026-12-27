"""Arguments communs aux étapes de la pipeline."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from smart.config import Settings


def parse_args(
    settings: Settings, step: str, description: str, argv: Sequence[str] | None = None
) -> argparse.Namespace:
    """Lit le dataset à traiter, avec les réglages du projet comme valeurs par défaut.

    Args:
        settings: Réglages du projet.
        step: Nom de l'étape, par exemple `extraction`.
        description: Description affichée dans l'aide.
        argv: Arguments à lire, ou `None` pour ceux de la ligne de commande.

    Returns:
        Les arguments lus : `dataset`, `version` et `data_dir`.
    """
    parser = argparse.ArgumentParser(prog=f"python -m smart.{step}", description=description)
    parser.add_argument("--dataset", default=settings.dataset, help="proprietaire/nom")
    parser.add_argument(
        "--version",
        type=int,
        default=settings.dataset_version,
        help="version figée du dataset (par défaut : SMART_DATASET_VERSION, sinon état actuel)",
    )
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    args = parser.parse_args(argv)
    if not args.dataset:
        parser.error("indiquer --dataset, ou SMART_DATASET dans .env")
    return args
