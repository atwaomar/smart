"""Écriture d'un dataset au format YOLO."""

import os
import shutil
from pathlib import Path
from typing import Any

import yaml

from smart.classes import CLASS_NAMES
from smart.extraction.ndjson import SPLITS

CONFIG_FILE = "config.yaml"


def format_labels(image: dict[str, Any]) -> str:
    """Convertit les boxes d'une image au format YOLO, sans les doublons.

    Args:
        image: Description de l'image dans l'export.

    Returns:
        Une ligne `classe x y largeur hauteur` par box. Le texte est vide s'il n'y a pas de box.
    """
    boxes = (image.get("annotations") or {}).get("boxes", [])
    lines = dict.fromkeys(f"{int(box[0])} {' '.join(map(str, box[1:]))}\n" for box in boxes)
    return "".join(lines)


def link_image(source: Path, target: Path) -> None:
    """Place une image dans le dataset, sans occuper d'espace en plus si possible.

    Args:
        source: Image d'origine.
        target: Emplacement à créer.
    """
    try:
        os.link(source, target)
    except OSError:  # liens physiques impossibles, par exemple entre deux disques
        shutil.copy2(source, target)


def write_config(root: Path) -> Path:
    """Écrit la configuration attendue par Ultralytics.

    Elle ne contient pas de chemin absolu : Ultralytics part alors du dossier du fichier.

    Args:
        root: Dossier du dataset préparé.

    Returns:
        Le fichier créé.
    """
    content = {split: f"images/{split}" for split in SPLITS}
    path = root / CONFIG_FILE
    text = yaml.safe_dump({**content, "names": dict(enumerate(CLASS_NAMES))}, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path
