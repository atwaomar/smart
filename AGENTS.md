# AGENTS.md

Projet SMART : détecter les mains et compter les doigts levés (classes `0_doigt` à `5_doigts`)
avec YOLO, puis entraîner, enregistrer, servir et monitorer le modèle.

## Commandes

- Installer : `uv sync`
- Tests et couverture : `uv run pytest --cov`
- Lint : `uv run ruff check .`
- Formatage : `uv run ruff format .`
- Hooks : `uv run pre-commit install` puis `uv run pre-commit run --all-files`

## Règles

- Python 3.12+, dépendances gérées avec `uv` dans `pyproject.toml` (pas de `requirements.txt`).
- Code dans `src/smart/`, une brique par sous-paquet : `extraction`, `validation`,
  `preparation`, `training`, `evaluation`, `registry`, `serving`, `monitoring`.
- Chaque module, classe et fonction publique a une docstring (style Google) et des type hints.
- Tout nouveau code a ses tests dans `tests/`.
- Messages de commit au format Conventional Commits, en français (voir le skill `commit`).
- Ne jamais commiter de `.env`, de secret, de dataset ni de poids (`.pt`, `.onnx`…).
- Jamais de `--no-verify`, jamais de `git push` sans demande explicite.
