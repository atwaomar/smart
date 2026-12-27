"""Ligne de commande de la préparation : `python -m smart.preparation`."""

import logging
import sys
from collections.abc import Sequence

from smart.cli import parse_args
from smart.config import load_settings
from smart.extraction.datalake import DatasetId
from smart.preparation.prepare import METADATA_FILE, check_validation, prepare_dataset

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Lance la préparation.

    Args:
        argv: Arguments à lire, ou `None` pour ceux de la ligne de commande.

    Returns:
        Le code de sortie : 0 en cas de succès, 1 sinon.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        settings = load_settings()
        args = parse_args(settings, "preparation", "Prépare le dataset pour YOLO.", argv)
        folder = DatasetId.parse(args.dataset, args.version).folder
        raw_dir = args.data_dir / "raw" / folder
        check_validation(raw_dir, args.data_dir / "reports" / folder / "validation.json")
        config = prepare_dataset(raw_dir, args.data_dir / "processed" / folder, settings.seed)
    except (OSError, ValueError) as error:
        logger.error("Préparation impossible : %s", error)
        return 1
    logger.info("%s", (config.parent / METADATA_FILE).read_text(encoding="utf-8").strip())
    logger.info("Dataset prêt : %s", config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
