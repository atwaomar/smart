"""Ligne de commande de la validation : `python -m smart.validation`."""

import logging
import sys
from collections.abc import Sequence

from smart.cli import parse_args
from smart.config import load_settings
from smart.extraction.datalake import DatasetId
from smart.validation.report import ValidationReport
from smart.validation.validate import validate_dataset

logger = logging.getLogger(__name__)

MAX_EXAMPLES = 6


def log_report(report: ValidationReport) -> None:
    """Affiche un résumé du rapport.

    Args:
        report: Rapport à afficher.
    """
    for split, count in report.images.items():
        logger.info("%s : %d images, %d photos d'origine", split, count, report.sources[split])
        logger.info("  boxes : %s", dict(sorted(report.boxes[split].items())))
    for level, problems in ((logging.WARNING, report.warnings), (logging.ERROR, report.errors)):
        for problem, items in problems.items():
            logger.log(level, "%s : %d", problem, len(items))
            for item in items[:MAX_EXAMPLES]:
                logger.log(level, "  - %s", item)


def main(argv: Sequence[str] | None = None) -> int:
    """Lance la validation.

    Args:
        argv: Arguments à lire, ou `None` pour ceux de la ligne de commande.

    Returns:
        Le code de sortie : 0 si le dataset est valide, 1 sinon.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        args = parse_args(
            load_settings(), "validation", "Contrôle les images et les annotations.", argv
        )
        folder = DatasetId.parse(args.dataset, args.version).folder
        report = validate_dataset(args.data_dir / "raw" / folder)
        path = args.data_dir / "reports" / folder / "validation.json"
        report.save(path)
    except (OSError, ValueError) as error:
        logger.error("Validation impossible : %s", error)
        return 1
    log_report(report)
    logger.info("Rapport complet : %s", path)
    if not report.is_valid:
        logger.error("Dataset refusé : corriger les erreurs ci-dessus")
        return 1
    logger.info("Dataset valide")
    return 0


if __name__ == "__main__":
    sys.exit(main())
