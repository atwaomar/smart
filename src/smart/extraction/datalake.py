"""Accès au datalake : la plateforme Ultralytics, via son SDK."""

import re
from dataclasses import dataclass
from typing import Self

from ultralytics_platform import NOT_GIVEN, Platform

_DATASET_PATTERN = re.compile(r"(?:ul://)?([\w.-]+)/(?:datasets/)?([\w.-]+)")


@dataclass(frozen=True)
class DatasetId:
    """Identifiant d'un dataset du datalake.

    Attributes:
        owner: Propriétaire du dataset.
        name: Nom du dataset dans son URL.
        version: Version figée, ou `None` pour l'état actuel.
    """

    owner: str
    name: str
    version: int | None = None

    @classmethod
    def parse(cls, text: str, version: int | None = None) -> Self:
        """Lit un identifiant de dataset.

        Args:
            text: `proprietaire/nom` ou `ul://proprietaire/datasets/nom`.
            version: Version figée, ou `None` pour l'état actuel.

        Returns:
            L'identifiant du dataset.

        Raises:
            ValueError: Si le format ou la version est invalide.
        """
        match = _DATASET_PATTERN.fullmatch(text.strip())
        if match is None or {".", ".."} & set(match.groups()):
            raise ValueError(f"Dataset invalide : {text!r} (attendu : proprietaire/nom)")
        if version is not None and version < 1:
            raise ValueError(f"Version invalide : {version} (attendu : 1 ou plus)")
        return cls(match[1], match[2], version)

    @property
    def folder(self) -> str:
        """Dossier relatif du dataset, distinct pour chaque version."""
        version = "latest" if self.version is None else f"v{self.version}"
        return f"{self.owner}/{self.name}/{version}"


def get_export_url(client: Platform, dataset: DatasetId) -> str:
    """Demande au datalake l'URL de l'export NDJSON d'un dataset.

    Args:
        client: Client de la plateforme Ultralytics.
        dataset: Dataset à exporter.

    Returns:
        L'URL signée, et temporaire, de l'export.
    """
    version = NOT_GIVEN if dataset.version is None else dataset.version
    return client.datasets.export(dataset.owner, dataset.name, v=version)["downloadUrl"]
