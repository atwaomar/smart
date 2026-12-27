"""Préparation d'un dataset validé pour l'entraînement."""

import json
import shutil
from collections import Counter
from pathlib import Path

from smart.extraction.download import ANNOTATIONS_FILE
from smart.extraction.ndjson import SPLITS, image_path, parse_export
from smart.preparation.splits import generate_splits, has_splits
from smart.preparation.yolo import CONFIG_FILE, format_labels, link_image, write_config

METADATA_FILE = "preparation.json"


def check_validation(raw_dir: Path, report_path: Path) -> None:
    """Vérifie que le dataset a été validé depuis sa dernière extraction.

    Args:
        raw_dir: Dossier créé par l'extraction.
        report_path: Rapport créé par la validation.

    Raises:
        FileNotFoundError: Si l'extraction ou la validation n'a pas été faite.
        ValueError: Si le rapport est périmé ou si le dataset a été refusé.
    """
    annotations = raw_dir / ANNOTATIONS_FILE
    if not annotations.exists():
        raise FileNotFoundError(f"{annotations} absent : lancer d'abord l'extraction")
    if not report_path.exists():
        raise FileNotFoundError(f"{report_path} absent : lancer d'abord la validation")
    if report_path.stat().st_mtime < annotations.stat().st_mtime:
        raise ValueError("le dataset a changé depuis la validation : la relancer")
    if not json.loads(report_path.read_text(encoding="utf-8"))["valid"]:
        raise ValueError(f"dataset refusé par la validation, voir {report_path}")


def prepare_dataset(raw_dir: Path, target: Path, seed: int) -> Path:
    """Convertit un dataset au format YOLO, avec ses splits et sa configuration.

    Le dossier `target` est entièrement recréé, sans toucher aux données brutes.

    Args:
        raw_dir: Dossier créé par l'extraction.
        target: Dossier du dataset préparé.
        seed: Graine utilisée si les splits doivent être générés.

    Returns:
        Le fichier de configuration à donner à Ultralytics.

    Raises:
        ValueError: Si les splits sont incomplets, vides, ou si deux images partagent un label.
    """
    export = parse_export((raw_dir / ANNOTATIONS_FILE).read_text(encoding="utf-8"))
    provided = has_splits(export.images)
    splits = (
        [image["split"] for image in export.images]
        if provided
        else generate_splits([image["file"] for image in export.images], seed)
    )
    counts = Counter(splits)
    if empty := [split for split in SPLITS if not counts[split]]:
        raise ValueError(f"splits sans image : {', '.join(empty)}")
    # `a.jpg` et `a.png` auraient le même fichier de labels.
    stems = {
        (split, Path(image["file"]).stem.casefold())
        for image, split in zip(export.images, splits, strict=True)
    }
    if len(stems) != len(export.images):
        raise ValueError("deux images d'un split ont le même nom, sans compter l'extension")

    # Construction à part puis renommage : une coupure ne laisse pas un dataset incomplet.
    building = target.with_name(target.name + ".tmp")
    shutil.rmtree(building, ignore_errors=True)
    for split in SPLITS:
        (building / "images" / split).mkdir(parents=True)
        (building / "labels" / split).mkdir(parents=True)
    for image, split in zip(export.images, splits, strict=True):
        name = image["file"]
        link_image(raw_dir / image_path(image), building / "images" / split / name)
        label = building / "labels" / split / f"{Path(name).stem}.txt"
        label.write_text(format_labels(image), encoding="utf-8")
    write_config(building)
    metadata = {
        "splits": "datalake" if provided else "generated",
        "seed": None if provided else seed,
        "images": {split: counts[split] for split in SPLITS},
    }
    (building / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if target.exists():
        shutil.rmtree(target)
    building.replace(target)
    return target / CONFIG_FILE
