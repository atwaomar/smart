---
name: commit
description: Écrire un message de commit clair, en français, au format Conventional Commits. À utiliser avant chaque commit.
---

# Commit

1. Lis `git status` et `git diff --cached` (ou `git diff` si rien n'est indexé).
2. Un commit = une intention. Si le diff mélange deux sujets, propose de le découper.
3. Écris le message au format `<type>(<portée>): <résumé>` :
   - type : `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `style`, `chore`, `ci`, `build` ;
   - portée, facultative : la brique touchée (`extraction`, `training`, `serving`, `monitoring`…) ;
   - résumé en français, au présent, en minuscules, sans point final, 60 caractères au plus.
4. Si c'est utile, ajoute un corps après une ligne vide : le pourquoi, pas le comment.
5. Si le hook Commitizen refuse le message, corrige le message et recommence.

## Interdits

- Jamais de `git commit --no-verify` : les hooks sont là pour être respectés.
- Jamais de `git push` : c'est l'humain qui pousse.
- Jamais de `.env`, de secret ni de poids `.pt` dans un commit.

## Exemples

- `chore: initialise le projet avec uv, ruff et pytest`
- `feat(training): ajoute le découpage train/val/test avec une seed`
- `fix(serving): corrige le total quand aucune main n'est détectée`
- `docs: explique comment lancer le serving dans le readme`
- À éviter : `update`, `fix bug`, `wip`
