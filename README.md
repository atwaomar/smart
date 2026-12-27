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

## MLflow

Les entraînements et les modèles sont suivis avec MLflow, hébergé par
[Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition).

1. Créer un compte Free Edition et ouvrir l'espace de travail.
2. Ouvrir **Settings > Developer > Access tokens > Manage > Generate new token**. Choisir une durée
   qui couvre tout le projet : sans durée, le token peut expirer après 14 jours.
   Scopes nécessaires (**Other APIs**) : `mlflow`, `unity-catalog`, `workspace` et `files`.
3. Mettre l'adresse de l'espace et le token dans `.env` (`DATABRICKS_HOST` et `DATABRICKS_TOKEN`).
4. Vérifier la connexion :

```bash
uv run python -m smart.tracking
```

## Pipeline de training

### 1. Datalake et extraction

Les images et les annotations sont gérées sur la [plateforme Ultralytics](https://platform.ultralytics.com).

1. Créer un dataset de type **detect**, avec les 6 classes dans l'ordre, de `0_doigt` à `5_doigts`.
2. Ajouter les images et dessiner une bounding box par main.
3. Créer une clé dans **Settings > API Keys**.
4. Copier `.env.example` en `.env`, puis y mettre la clé et l'identifiant du dataset.

Télécharger le dataset :

```bash
uv run python -m smart.extraction
uv run python -m smart.extraction --dataset proprietaire/nom --version 1
```

Résultat, dans `data/raw/<proprietaire>/<nom>/<version>/` :

- `images/<split>/` : les images ;
- `annotations.ndjson` : les classes et les bounding boxes. Il est écrit en dernier, donc sa
  présence indique que l'extraction est complète.

Après une coupure, relancer la commande : seules les images manquantes sont téléchargées. Pour un
entraînement reproductible, utiliser une version figée (onglet **Versions** du dataset).

### 2. Validation

```bash
uv run python -m smart.validation
```

Contrôle le dataset téléchargé et écrit le rapport dans
`data/reports/<proprietaire>/<nom>/<version>/validation.json`.

- **Erreurs** (code de sortie 1, le dataset est refusé) : image manquante ou illisible, classe
  inconnue ou absente d'un split, box mal formée, sans surface ou hors de l'image, même photo dans
  plusieurs splits.
- **Avertissements** : image sans box, box en double ou minuscule, classe rare, taille d'image
  inattendue, noms de classes différents de ceux du sujet.

Les corrections se font sur la plateforme Ultralytics, puis dans une nouvelle version du dataset.

### 3. Préparation

```bash
uv run python -m smart.preparation
```

Crée le dataset au format YOLO dans `data/processed/<proprietaire>/<nom>/<version>/`. Le dataset
doit d'abord avoir été validé.

- `images/<split>/` et `labels/<split>/` : les images et leurs boxes, sans les doublons ;
- `config.yaml` : la configuration à donner à Ultralytics, avec les noms de classes du sujet ;
- `preparation.json` : l'origine des splits, la seed et le nombre d'images par split.

Les splits du datalake sont gardés. S'il n'y en a pas, ils sont tirés au sort à 60 % / 20 % / 20 %
avec la seed `SMART_SEED`, sans séparer les variantes d'une même photo.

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

Les instructions pour lancer les étapes suivantes et le serving seront ajoutées avec ces briques.
