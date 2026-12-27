"""Répartition des images entre train, val et test."""

import random
from typing import Any

from smart.validation.images import source_name

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2


def has_splits(images: list[dict[str, Any]]) -> bool:
    """Indique si le datalake fournit déjà les splits.

    Args:
        images: Descriptions des images dans l'export.

    Returns:
        `True` si chaque image a un split, `False` si aucune n'en a.

    Raises:
        ValueError: Si seulement une partie des images a un split.
    """
    assigned = sum(bool(image.get("split")) for image in images)
    if 0 < assigned < len(images):
        raise ValueError(
            f"{len(images) - assigned} images n'ont pas de split, les autres en ont un"
        )
    return assigned > 0


def generate_splits(files: list[str], seed: int) -> list[str]:
    """Répartit aléatoirement les images : 60 % train, 20 % val et 20 % test.

    Les variantes d'une même photo restent ensemble, pour que le modèle ne soit pas évalué sur une
    photo déjà vue. Les proportions portent donc sur les photos d'origine.

    Args:
        files: Noms des images.
        seed: Graine du tirage : la même donne toujours la même répartition.

    Returns:
        Le split de chaque image, dans le même ordre.
    """
    # Le tri rend le tirage indépendant de l'ordre des images dans l'export.
    sources = sorted({source_name(file) for file in files})
    random.Random(seed).shuffle(sources)
    train_end = round(TRAIN_RATIO * len(sources))
    val_end = round((TRAIN_RATIO + VAL_RATIO) * len(sources))
    splits = {
        source: "train" if index < train_end else "val" if index < val_end else "test"
        for index, source in enumerate(sources)
    }
    return [splits[source_name(file)] for file in files]
