"""Ligne de commande de l'extraction : `python -m smart.extraction`."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
from ultralytics_platform import APIConnectionError, APIError, Platform

from smart.config import Settings, load_settings
from smart.extraction.datalake import DatasetId
from smart.extraction.download import extract_dataset

logger = logging.getLogger(__name__)


def parse_args(settings: Settings, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Lit les arguments, avec les réglages du projet comme valeurs par défaut.

    Args:
        settings: Réglages du projet.
        argv: Arguments à lire, ou `None` pour ceux de la ligne de commande.

    Returns:
        Les arguments lus.
    """
    parser = argparse.ArgumentParser(
        prog="python -m smart.extraction",
        description="Télécharge le dataset annoté depuis la plateforme Ultralytics.",
    )
    parser.add_argument("--dataset", default=settings.dataset, help="proprietaire/nom")
    parser.add_argument(
        "--version",
        type=int,
        default=settings.dataset_version,
        help="version figée du dataset (par défaut : état actuel)",
    )
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    args = parser.parse_args(argv)
    if not args.dataset:
        parser.error("indiquer --dataset, ou SMART_DATASET dans .env")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Lance l'extraction.

    Args:
        argv: Arguments à lire, ou `None` pour ceux de la ligne de commande.

    Returns:
        Le code de sortie : 0 en cas de succès, 1 sinon.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for name in ("httpx", "httpx2"):  # évite de logger les URL signées
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        settings = load_settings()
        args = parse_args(settings, argv)
        dataset = DatasetId.parse(args.dataset, args.version)
        with (
            Platform(api_key=settings.api_key) as platform,
            httpx.Client(timeout=60, follow_redirects=True) as http,
        ):
            target = extract_dataset(platform, http, dataset, args.data_dir / "raw")
    except APIError as error:
        logger.error("Le datalake a refusé la demande (HTTP %d)", error.status_code)
        if error.status_code in {401, 403, 404}:
            logger.error("Vérifier ULTRALYTICS_API_KEY, le nom du dataset et sa version")
        return 1
    except httpx.HTTPStatusError as error:
        logger.error("Export non téléchargé : HTTP %d", error.response.status_code)
        return 1
    except (APIConnectionError, httpx.HTTPError, OSError, RuntimeError, ValueError) as error:
        logger.error("Extraction échouée : %s", error)
        return 1
    logger.info("Dataset disponible dans %s", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
