# Annexe — Déclaration transparente d'utilisation de l'intelligence artificielle

Conformément aux consignes du document de projet (*Optimisation et Théorie de la Décision*, Master 1 CSSD, Université Paris 8, *Projet.pdf*, p. 1), cette annexe détaille de manière transparente le recours aux outils d'intelligence artificielle au cours de ce projet.

## 1. Outils utilisés

- **Google Antigravity** (assistant de développement et de planification basé sur le modèle Gemini ; version numérique exacte non exposée par l'interface, utilisé en décembre 2026) : cadrage méthodologique, implémentation Python, tests, analyses statistiques, rédaction structurée du rapport et revue critique multi-agents.
- **GitHub Copilot** (assistant intégré dans l'éditeur, utilisé en décembre 2026) : synthèse des sources locales et appui à la préparation du support de soutenance (`soutenance/soutenance.tex`).

## 2. Identification des parties concernées et nature de l'utilisation

| Section / Partie du projet | Nature de l'utilisation | Rôle de l'étudiant (vérification & décisions) |
| :--- | :--- | :--- |
| **§1 & Références (étude bibliographique)** | Aide à la recherche bibliographique, structuration des références (PSO, Hooke-Jeeves, PSO mémétique, TPE, tests statistiques) et vérification des dates de consultation. | Sélection des sources pertinentes, lecture des supports de cours S7 et validation des citations. |
| **§2 (modélisation mathématique)** | Formulation de l'espace normalisé $[0, 1]^d$, équations PSO, schéma mémétique *Pattern Search* et pseudocode. | Choix du modèle `MLPClassifier`, validation du codage log/discret et vérification ligne à ligne des équations face au code. |
| **§3 (`src/pso_hpo/*.py`, `app.py`, `scripts/`, `tests/`)** | Génération assistée et structuration des modules Python, de l'application Streamlit, des scripts et de la suite de tests. | Revue complète du code, contrôle anti-*data leakage* sur les variables glissantes F1 et exécution des `94` tests `pytest` et du linter `ruff`. |
| **§4 (expérimentations & graphiques)** | Écriture du runner parallèle `benchmark.py` et des scripts `matplotlib` dans `plots.py`. | Lancement réel de toutes les campagnes (`results/`, `results/revised/`, `results/extended/`), contrôle de tous les chiffres et inspection visuelle des figures. |
| **§5 & §6 (analyse, conclusion & soutenance)** | Aide à l'analyse statistique (puissance sous ex-æquo, *regime shift* F1 2024), structuration du rapport PDF, du `README.md` et des slides Beamer (`soutenance/`). | Interprétation honnête des résultats, vérification des bornes statistiques et maîtrise orale de l'ensemble du livrable. |

## 3. Principaux prompts utilisés et synthèses retenues

1. *« Analyse les exigences et le barème du Projet 11 dans `Projet.pdf` (p. 1, 9–10, 12–13) en lien avec nos supports de cours d'optimisation (PSO, gradient, métaheuristiques). »* → Synthèse retenue : choix des 5 hyperparamètres d'un `MLPClassifier` et conception d'un protocole à budget d'évaluations constant.
2. *« Conçois une architecture Python modulaire (`pso-hpo`) avec espace normalisé log/discret $[0, 1]^5$, trois jeux de données réels sans fuite temporelle, hybridation mémétique PSO + Pattern Search et comparaison avec Random Search et Optuna TPE. »* → Sortie vérifiée : modules `src/pso_hpo/`, script `scripts/prepare_data.py` avec décalage `.shift(1)` et agrégation écurie avant décalage.
3. *« Audite le protocole expérimental sur F1 et l'ablation PSO : vérifie l'absence de fuite dans les plis CV et propose une campagne d'ablation reproductible à 120 appels. »* → Sortie vérifiée : ajout de la validation chronologique expansive (`2021`–`2023`) et des ablations `pso_ls_stagnation` / `pso_final_polish` dans `results/revised/` et `results/extended/`.
4. *« Construis une interface Streamlit en lecture seule (`app.py`) et un support Beamer (`soutenance/soutenance.tex`) fidèles aux CSV/JSON archivés. »* → Sortie vérifiée : viewer sans réentraînement vérifié par `test_app.py` et diaporama centré sur les résultats réels.
5. *« Effectue une revue critique multi-agents du code, des statistiques, des rapports et de la soutenance pour corriger les incohérences avant rendu. »* → Sortie vérifiée : correction des gardes CV temporels, ajout de tests, diagnostic du *regime shift* F1 2024 et synchronisation des rapports FR/EN.

## 4. Vérifications et responsabilité

- Tous les résultats chiffrés proviennent exclusivement des campagnes locales enregistrées dans `results/`, `results/revised/` et `results/extended/` (`summary.csv`, `wilcoxon.csv` et `*/runs.json`).
- Les `94` cas de tests automatisés collectés (`uv run pytest -v`) vérifient notamment le décodage des bornes, l'absence de fuite temporelle sur les données F1, le comptage strict du budget, les gardes CLI et la reproductibilité par graine ; `uv run ruff check .` valide la qualité du code.
- L'étudiant assume l'entière responsabilité du contenu technique, des choix méthodologiques et de la défense orale des résultats.
