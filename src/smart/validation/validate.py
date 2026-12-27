"""Validation d'un dataset téléchargé par l'extraction."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from smart.extraction.download import ANNOTATIONS_FILE
from smart.extraction.ndjson import image_path, parse_export
from smart.validation.annotations import check_balance, check_boxes, check_classes
from smart.validation.images import check_leaks, inspect_image, source_name
from smart.validation.report import ValidationReport

MAX_WORKERS = 8


def validate_dataset(dataset_dir: Path) -> ValidationReport:
    """Contrôle les images et les annotations d'un dataset.

    Args:
        dataset_dir: Dossier créé par l'extraction.

    Returns:
        Le rapport de validation.

    Raises:
        FileNotFoundError: Si l'extraction n'a pas été faite ou n'est pas complète.
    """
    annotations = dataset_dir / ANNOTATIONS_FILE
    if not annotations.exists():
        raise FileNotFoundError(f"{annotations} absent : lancer d'abord l'extraction")
    export = parse_export(annotations.read_text(encoding="utf-8"))
    report = ValidationReport()
    if not export.images:
        report.errors["dataset vide"].append(str(dataset_dir))
        return report

    check_classes(export, report)
    paths = [dataset_dir / image_path(image) for image in export.images]
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        inspected = list(pool.map(inspect_image, paths, export.images))

    contents, sources = [], []
    for image, (digest, problem) in zip(export.images, inspected, strict=True):
        name, split = image["file"], image.get("split") or "unsplit"
        report.images[split] += 1
        sources.append((source_name(name), split, name))
        if digest is not None:
            contents.append((digest, split, name))
        if problem is not None:
            problems = report.errors if digest is None else report.warnings
            problems[problem].append(name)
        check_boxes(image, report)
    report.sources.update(split for _, split in {(key, split) for key, split, _ in sources})

    check_balance(report)
    check_leaks(sources, "photos présentes dans plusieurs splits", report)
    check_leaks(contents, "images identiques dans plusieurs splits", report)
    return report
