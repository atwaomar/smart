"""Contrôles des classes et des bounding boxes."""

from typing import Any

from smart.classes import CLASS_NAMES
from smart.extraction.ndjson import DatasetExport
from smart.validation.report import ValidationReport

EDGE_TOLERANCE = 1e-3
"""Dépassement toléré au bord de l'image, pour les arrondis."""

MIN_BOX_AREA = 5e-4
"""Part de l'image sous laquelle une box est jugée minuscule."""

MIN_CLASS_RATIO = 0.25
"""Part de la classe la plus fréquente sous laquelle une classe est jugée rare."""


def check_classes(export: DatasetExport, report: ValidationReport) -> None:
    """Vérifie que le dataset a les classes imposées par le sujet, dans l'ordre.

    Args:
        export: Dataset à contrôler.
        report: Rapport à compléter.
    """
    names = export.header.get("class_names", {})
    if set(names) != {str(class_id) for class_id in range(len(CLASS_NAMES))}:
        report.errors["classes différentes de 0 à 5"].append(", ".join(names))
        return
    for class_id, expected in enumerate(CLASS_NAMES):
        if names[str(class_id)] != expected:
            report.warnings["noms de classes à remplacer"].append(
                f"{names[str(class_id)]} -> {expected}"
            )


def check_boxes(image: dict[str, Any], report: ValidationReport) -> None:
    """Vérifie les boxes d'une image et les compte par classe.

    Args:
        image: Description de l'image dans l'export.
        report: Rapport à compléter.
    """
    name = image["file"]
    boxes = (image.get("annotations") or {}).get("boxes", [])
    if not boxes:
        report.warnings["images sans box"].append(name)
    if len({tuple(box) for box in boxes}) < len(boxes):
        report.warnings["boxes en double"].append(name)
    for box in boxes:
        if len(box) != 5:
            report.errors["boxes mal formées"].append(name)
            continue
        class_id, x, y, width, height = box
        if class_id not in range(len(CLASS_NAMES)):
            report.errors["classes inconnues"].append(name)
            continue
        report.boxes[image.get("split") or "unsplit"][CLASS_NAMES[int(class_id)]] += 1
        if not (width > 0 and height > 0):
            report.errors["boxes sans surface"].append(name)
        elif not all(
            size / 2 - EDGE_TOLERANCE <= center <= 1 - size / 2 + EDGE_TOLERANCE
            for center, size in ((x, width), (y, height))
        ):
            report.errors["boxes hors de l'image"].append(name)
        elif width * height < MIN_BOX_AREA:
            report.warnings["boxes minuscules"].append(name)


def check_balance(report: ValidationReport) -> None:
    """Vérifie que chaque classe est assez présente dans chaque split.

    Args:
        report: Rapport à compléter, où les boxes sont déjà comptées.
    """
    for split in report.images:
        counts = report.boxes[split]
        largest = max(counts.values(), default=0)
        for name in CLASS_NAMES:
            if counts[name] == 0:
                report.errors["classes absentes d'un split"].append(f"{split} : {name}")
            elif counts[name] < MIN_CLASS_RATIO * largest:
                report.warnings["classes rares"].append(
                    f"{split} : {name} ({counts[name]} boxes, contre {largest} au maximum)"
                )
