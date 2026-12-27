"""Téléchargement d'un dataset annoté : images et annotations."""

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from ultralytics_platform import Platform

from smart.extraction.datalake import DatasetId, get_export_url
from smart.extraction.ndjson import image_path, parse_export, write_annotations

logger = logging.getLogger(__name__)

ANNOTATIONS_FILE = "annotations.ndjson"
MAX_WORKERS = 8


def extract_dataset(
    platform: Platform, http: httpx.Client, dataset: DatasetId, raw_dir: Path
) -> Path:
    """Télécharge un dataset annoté depuis le datalake.

    Les images déjà présentes sont gardées, ce qui permet de reprendre après une coupure.
    Le fichier d'annotations est écrit en dernier : sa présence indique une extraction complète.

    Args:
        platform: Client de la plateforme Ultralytics.
        http: Client HTTP pour télécharger les fichiers.
        dataset: Dataset à télécharger.
        raw_dir: Dossier des données brutes.

    Returns:
        Le dossier du dataset téléchargé.

    Raises:
        ValueError: Si l'export est invalide ou si deux images ont le même chemin.
        RuntimeError: Si des images n'ont pas pu être téléchargées.
    """
    response = http.get(get_export_url(platform, dataset))
    response.raise_for_status()
    export = parse_export(response.content.decode("utf-8"))

    target = raw_dir / dataset.folder
    urls = {target / image_path(image): image["url"] for image in export.images}
    # Windows et macOS ne distinguent pas les majuscules dans les noms de fichiers.
    if len({str(path).casefold() for path in urls}) != len(export.images):
        raise ValueError("Export invalide : plusieurs images ont le même nom dans un split")

    annotations = target / ANNOTATIONS_FILE
    annotations.unlink(missing_ok=True)
    missing = {path: url for path, url in urls.items() if not path.exists()}
    logger.info("%d images, dont %d à télécharger", len(urls), len(missing))
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        results = pool.map(lambda item: _download_image(http, *item), missing.items())
        failures = sum(not success for success in results)
    if failures:
        raise RuntimeError(f"{failures} images non téléchargées : relancer pour reprendre")

    target.mkdir(parents=True, exist_ok=True)
    write_annotations(export, annotations)
    return target


def _download_image(http: httpx.Client, path: Path, url: str) -> bool:
    """Télécharge une image et indique si le téléchargement a réussi."""
    try:
        response = http.get(url)
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        # Le message d'origine contient l'URL signée : on ne garde que le code.
        logger.warning("Échec pour %s : HTTP %d", path.name, error.response.status_code)
        return False
    except httpx.HTTPError as error:
        logger.warning("Échec pour %s : %s", path.name, type(error).__name__)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fichier temporaire puis renommage : une coupure ne laisse pas d'image tronquée.
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(response.content)
    partial.replace(path)
    return True
