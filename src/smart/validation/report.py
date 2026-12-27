"""Rapport de validation d'un dataset."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ValidationReport:
    """Problèmes et statistiques d'un dataset.

    Attributes:
        errors: Problèmes bloquants, avec les éléments concernés.
        warnings: Problèmes à surveiller, avec les éléments concernés.
        images: Nombre d'images par split.
        sources: Nombre de photos d'origine par split, sans compter leurs variantes.
        boxes: Nombre de boxes par split, puis par classe.
    """

    errors: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    warnings: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    images: Counter[str] = field(default_factory=Counter)
    sources: Counter[str] = field(default_factory=Counter)
    boxes: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))

    @property
    def is_valid(self) -> bool:
        """Indique si le dataset peut être utilisé pour l'entraînement."""
        return not self.errors

    def save(self, path: Path) -> None:
        """Écrit le rapport en JSON.

        Args:
            path: Fichier à créer ou à remplacer.
        """
        content = {
            "valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "images": self.images,
            "sources": self.sources,
            "boxes": {split: dict(sorted(count.items())) for split, count in self.boxes.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
