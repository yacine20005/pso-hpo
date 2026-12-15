# Annexe B — Déclaration d'utilisation de l'intelligence artificielle

Conformément aux consignes du document de projet (*Optimisation et Théorie de la Décision*, Master 1 CSSD, Université Paris 8, p. 1), cette annexe détaille de manière transparente le recours aux outils d'intelligence artificielle au cours de ce projet.

## 1. Outil utilisé

- **Outil** : Google Antigravity (assistant de développement et de planification basé sur le modèle Gemini).
- **Outil** : GitHub Copilot (Copilot SDK dans VS Code), utilisé pour reprendre le code, l'application, les expériences et les rapports en français et en anglais.

## 2. Identification des parties concernées et nature de l'utilisation

| Partie du projet | Nature de l'utilisation | Rôle de l'étudiant (vérification & décisions) |
| :--- | :--- | :--- |
| **Cadrage & architecture** | Discussion interactive des choix techniques (représentation normalisée $[0, 1]^d$, choix du modèle `MLPClassifier`, sélection des 3 jeux de données automobiles et F1). | Définition des objectifs, sélection du sujet 11, choix thématique automobile / F1, validation du schéma mémétique et du budget expérimental (`120` évaluations × `10` runs). |
| **Modélisation & implémentation Python** | Génération assistée et structuration des modules `src/pso_hpo/*.py`, de l'interface `app.py`, du script `scripts/prepare_data.py` et des tests `tests/*.py`. | Revue du code, contrôle des variables glissantes F1 et des splits, exécution des tests et du linter `ruff`. |
| **Expérimentations & graphiques** | Écriture du runner parallèle `benchmark.py` et des scripts `matplotlib` dans `plots.py`. | Lancement réel de tous les benchmarks (`4 × 10 × 120` évaluations par jeu de données), vérification de tous les chiffres produits dans `results/summary.csv` et `results/wilcoxon.csv`, et inspection visuelle des figures. |
| **Rédaction du rapport & README** | Structuration du plan académique et mise en forme Markdown / PDF. | Vérification ligne par ligne de la cohérence entre les tableaux, les figures, les formules mathématiques et les résultats mesurés. |

## 3. Principaux prompts utilisés

1. *Exploration des cours d'Optimisation (PSO, Recuit Simulé, Tabou, Gradient) et de ML, puis analyse des exigences et du barème du Projet 11.*
2. *Conception pas-à-pas de l'architecture (espace normalisé logarithmique/discret, choix de jeux de données réels dans le domaine automobile/sport automobile sans fuite temporelle, hybridation mémétique PSO + Pattern Search, protocole équitable à budget d'évaluations constant et comparaison avec Optuna TPE).*
3. *Implémentation modulaire sans sur-ingénierie, tests de convergence sur Sphère 5D / Rastrigin 5D, benchmark multi-graines et synthèse des résultats.*

## 4. Vérifications et responsabilité

- Les résultats chiffrés proviennent des campagnes locales enregistrées dans `results/`, `results/revised/` et `results/extended/`.
- Les tests unitaires et d'intégration (`pytest`) vérifient notamment le décodage des bornes, l'absence de fuite temporelle sur les données F1, le comptage strict du budget et la reproductibilité par graine.
- L'étudiant assume l'entière responsabilité du contenu technique, des choix méthodologiques et de l'interprétation des résultats.
