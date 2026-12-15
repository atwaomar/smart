# SMART

Reconnaissance du nombre de doigts levés sur une ou plusieurs mains avec YOLO (Ultralytics),
avec la chaîne MLOps : datalake, pipeline de training, metadata store, model registry,
serving et monitoring.

Classes : `0_doigt`, `1_doigt`, `2_doigts`, `3_doigts`, `4_doigts`, `5_doigts`.

## Prérequis

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
uv sync
uv run pre-commit install
```

Le hook `pre-commit` lance ruff (lint et formatage). Le hook `commit-msg` lance Commitizen et
refuse les messages qui ne suivent pas [Conventional Commits](https://www.conventionalcommits.org/fr/).

## Développement

```bash
uv run ruff check .          # lint
uv run ruff format .         # formatage
uv run pytest --cov          # tests et couverture
uv run pre-commit run --all-files
```

## Structure

```text
src/smart/
├── extraction/    # téléchargement du dataset depuis le datalake
├── validation/    # contrôles du dataset
├── preparation/   # format YOLO, splits, config Ultralytics
├── training/      # entraînement YOLO
├── evaluation/    # métriques et artefacts
├── registry/      # model registry
├── serving/       # application web temps réel
└── monitoring/    # métriques du serving
tests/
```

Les instructions pour lancer la pipeline de training et le serving seront ajoutées avec ces briques.
