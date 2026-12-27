"""Contrôles des fichiers images et des fuites entre splits."""

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PIL import Image

from smart.validation.report import ValidationReport

_ROBOFLOW_SUFFIX = re.compile(r"\.rf\.\w+\.\w+$")


def source_name(file: str) -> str:
    """Donne le nom de la photo d'origine d'une image.

    Roboflow nomme les variantes d'une photo `<photo>.rf.<empreinte>.jpg`.

    Args:
        file: Nom du fichier image.

    Returns:
        Le même nom pour toutes les variantes d'une photo.
    """
    return _ROBOFLOW_SUFFIX.sub("", file)


def inspect_image(path: Path, image: dict[str, Any]) -> tuple[str | None, str | None]:
    """Ouvre une image et calcule l'empreinte de son contenu.

    Args:
        path: Fichier à ouvrir.
        image: Description de l'image dans l'export.

    Returns:
        L'empreinte et le problème rencontré. L'un des deux est `None`, sauf si l'image est
        lisible mais n'a pas la taille annoncée.
    """
    if not path.exists():
        return None, "images manquantes"
    try:
        with Image.open(path) as opened:
            opened.load()
            size = opened.size
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None, "images illisibles"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = (image.get("width", size[0]), image.get("height", size[1]))
    return digest, None if size == expected else "tailles d'image inattendues"


def check_leaks(
    items: Iterable[tuple[str, str, str]], problem: str, report: ValidationReport
) -> None:
    """Vérifie qu'une même photo n'est pas dans plusieurs splits.

    Args:
        items: Pour chaque image, une clé commune aux copies, son split et son nom.
        problem: Nom du problème à signaler.
        report: Rapport à compléter.
    """
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key, split, name in items:
        groups[key].append((split, name))
    for copies in groups.values():
        if len({split for split, _ in copies}) > 1:
            report.errors[problem].append(", ".join(f"{split}/{name}" for split, name in copies))
