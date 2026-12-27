"""Lecture et écriture de l'export NDJSON d'un dataset Ultralytics.

La première ligne décrit le dataset, chaque ligne suivante décrit une image et ses annotations.
"""

import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

SPLITS: tuple[str, ...] = ("train", "val", "test")
"""Splits reconnus par le datalake."""


@dataclass(frozen=True)
class DatasetExport:
    """Contenu d'un export.

    Attributes:
        header: Description du dataset, dont ses classes.
        images: Une description par image, dont ses annotations.
    """

    header: dict[str, Any]
    images: list[dict[str, Any]]


def parse_export(text: str) -> DatasetExport:
    """Lit un export NDJSON.

    Args:
        text: Contenu de l'export.

    Returns:
        Le dataset et ses images.

    Raises:
        ValueError: Si l'export n'a pas le format attendu.
    """
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not records or records[0].get("type") != "dataset":
        raise ValueError("Export invalide : la première ligne doit décrire le dataset")
    return DatasetExport(records[0], [r for r in records[1:] if r.get("type") == "image"])


def image_path(image: dict[str, Any]) -> Path:
    """Donne le chemin local d'une image, relatif au dossier du dataset.

    Args:
        image: Description de l'image dans l'export.

    Returns:
        `images/<split>/<fichier>`, ou `images/unsplit/<fichier>` sans split.

    Raises:
        ValueError: Si le split est inconnu ou si le nom de fichier n'est pas un nom simple.
    """
    name, split = image["file"], image.get("split")
    if split and split not in SPLITS:
        raise ValueError(f"Split inconnu pour {name!r} : {split!r}")
    # PureWindowsPath reconnaît `/`, `\` et les lecteurs, quel que soit le système.
    if name in {"", ".", ".."} or PureWindowsPath(name).name != name:
        raise ValueError(f"Nom de fichier invalide : {name!r}")
    return Path("images", split or "unsplit", name)


def write_annotations(export: DatasetExport, path: Path) -> None:
    """Écrit les annotations, sans les URL temporaires des images.

    Args:
        export: Export à écrire.
        path: Fichier NDJSON à créer ou à remplacer.
    """
    images = [{k: v for k, v in image.items() if k != "url"} for image in export.images]
    lines = [json.dumps(record, ensure_ascii=False) for record in (export.header, *images)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
