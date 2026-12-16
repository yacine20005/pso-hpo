# PSO-HPO — Memetic Hybrid PSO + Pattern Search for ML Hyperparameter Optimization

Automated Hyperparameter Optimization (HPO) engine combining **Linear Inertia-Decay Particle Swarm Optimization (PSO)** with **Lamarckian Memetic Pattern Search**. An ablation study separates stagnation-triggered search from final polishing; comparison methods include **Random Search**, **Pure PSO**, and **Optuna (TPE)**.

Built as a clean, self-contained Python package with a `uv` workflow, `pytest` test suite, CLI, Matplotlib reporting pipeline, and lightweight Streamlit UI.

**Sujet 11 — Université Paris 8.** L’outil compare la recherche aléatoire, le PSO seul et le PSO hybride à budget égal. Optuna TPE sert de point de comparaison supplémentaire. Voir le [rapport en français](report/rapport.pdf) ([English report](report/report_en.pdf)) et l’[annexe d’utilisation de l’IA](report/annexe_ia.md).

---

## Initial benchmark (120-call ceiling × 10 runs)

The table below is the original benchmark campaign. Its F1 validation used shuffled
stratified folds; the separate revised pilot below uses chronological folds and should not
be compared as if the protocols were identical.

All methods optimize 5 `MLPClassifier` hyperparameters (`learning_rate_init`, `alpha`, `n_layers`, `n_neurons`, `batch_size`) inside anti-data-leakage scikit-learn `Pipeline`s using identical CV folds and an untouched hold-out `X_test`.

| Dataset | Split & CV | Default MLP Test Acc | Random Search (Test Acc) | Pure PSO (Test Acc) | **Hybrid PSO+LS (Test Acc)** | Optuna TPE (Test Acc) | Wilcoxon Hybrid vs Random (CV) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI Vehicle Silhouettes** (846×18, 4 classes) | Stratified 80/20, 5-fold CV | 78.82% | 83.59% ± 2.81% | 83.94% ± 1.86% | **84.35% ± 2.42%** (best CV **85.65%**) | 82.47% ± 2.49% | **$p = 0.0371$** |
| **UCI Car Evaluation** (1,728×6 cat, 4 classes) | Stratified 80/20, 5-fold CV | 97.40% | **100.00% ± 0.00%** | **100.00% ± 0.00%** | **99.94% ± 0.12%** (best CV **100.00%**) | 99.91% ± 0.20% | **$p = 0.0391$** |
| **F1 Top-10 Points 2018–2024** (2,979×14, binary) | Temporal hold-out (`2018–23` → `2024`), 3 shuffled stratified CV folds | **84.97%** | 83.95% ± 0.65% | 84.18% ± 0.35% | **84.09% ± 0.31%** (best CV **77.84%**) | 84.32% ± 0.40% | $p = 0.0645$ |

Test accuracies are mean ± sample standard deviation over the 10 runs. Best CV is the
best run, not the mean. Wilcoxon p-values are nominal (no multiplicity adjustment);
they are exploratory and do not establish superiority over PSO alone.

**Highlights:**
- **Fastest measured runtime in the initial campaign**: `64.1s` (`vehicle`), `62.8s` (`car`), `61.2s` (`f1`) — up to **41% faster than Random Search**. The cache and training costs were not isolated as causes (`103–110` unique evaluations per `120` budget calls).
- **Stronger generalization on non-linear tabular data**: +5.53 percentage points over default `MLPClassifier` on Vehicle Silhouettes and +2.54 points on Car Evaluation.
- **Generalization on F1**: the initial campaign used shuffled CV (`84.09%` vs `84.97%` Default MLP on 2024), and the 120-call chronological ablation confirms the same ordering (`84.20%` Hybrid, `84.38%` PSO vs `84.97%` Default MLP). Inspecting `data/f1_points_2018_2024.csv` shows a 2024 regime shift: the `grid <= 10` heuristic jumps from `74.76%` (2018–2023) to `83.72%` in 2024.

<p align="center">
  <img src="results/figures/convergence_vehicle.png" width="48%" alt="Convergence on Vehicle Silhouettes" />
  <img src="results/figures/exploration_exploitation_f1.png" width="48%" alt="Exploration vs Exploitation on Formula 1" />
</p>

<p align="center">
  <img src="results/figures/boxplots_comparison.png" width="96%" alt="Validation Error Distribution Across Datasets" />
</p>

## Revised pilot (30-call ceiling × 3 runs)

This short exploratory pilot adds expanding-window F1 validation (train through 2020,
validate 2021; then through 2021/2022; then through 2022/2023) and two PSO ablations.
The untouched test season remains 2024. Vehicle and Car keep the original stratified
folds. The full six-method results and paired comparisons are in
[the French report](report/rapport.md).

| Dataset | Method | Mean CV accuracy | Mean test accuracy |
| :--- | :--- | ---: | ---: |
| Vehicle | Default MLP | 79.29% | 78.82% |
| | PSO | 84.32% | 83.14% |
| | **Hybrid PSO+LS** | **84.81%** | **84.51%** |
| Car | Default MLP | 95.37% | 97.40% |
| | PSO | 99.52% | **100.00%** |
| | Hybrid PSO+LS | 99.52% | 99.90% |
| F1 | Default MLP | 78.11% | **84.97%** |
| | PSO | 78.76% | 83.79% |
| | **Hybrid PSO+LS** | **78.76%** | 83.92% |

With only three paired runs, no comparison is statistically conclusive (all Holm-adjusted
p-values are 1.0). At 30 calls, the stagnation-triggered local search does not run; the
hybrid therefore matches the final-polish ablation. Treat this as a pipeline check, not
evidence that the full hybrid is superior. The stronger planned experiment is 30 seeds
with 120 calls per method; it takes substantially longer.

## PSO ablation (120 calls × 10 runs)

The completed [ablation campaign](results/extended/summary.csv) compares four PSO variants
using seeds 0–9 on each dataset. F1 uses chronological validation; Random Search and
Optuna were not rerun in this campaign. Mean accuracy is shown below:

| Dataset | Method | CV | Test |
| :--- | :--- | ---: | ---: |
| Vehicle | PSO / stagnation LS / final polish / full hybrid | 84.97 / 85.19 / 85.15 / 85.21% | 83.94 / 84.65 / 83.47 / 84.35% |
| Car | PSO / stagnation LS / final polish / full hybrid | 99.85 / 99.84 / 99.86 / 99.82% | 100.00 / 99.97 / 100.00 / 99.94% |
| F1 | PSO / stagnation LS / final polish / full hybrid | 79.02 / 79.05 / 79.02 / 79.05% | 84.38 / 84.15 / 84.34 / 84.20% |

Stagnation search triggered in 10/10, 8/10 and 8/10 hybrid runs on Vehicle, Car and F1.
All nine Holm-adjusted p-values are 1.0; this does not establish superiority or
equivalence. The default MLP scores 84.97% on F1's 2024 test. Ten seeds are still limited.

---

## Method & Design Choices

1. **Normalized Mixed Search Space ($[0, 1]^d \to \Omega$)**:
   - `learning_rate_init` $\in [10^{-4}, 10^{-1}]$ and `alpha` $\in [10^{-5}, 10^{-1}]$ are decoded on a **logarithmic scale** so particles explore all orders of magnitude evenly.
   - `n_layers` $\in \{1, 2, 3\}$, `n_neurons` $\in \{16, 24, \dots, 128\}$, and `batch_size` $\in \{16, 32, \dots, 256\}$ snap cleanly to valid discrete grids.
2. **Memetic Hybrid PSO + Adaptive Pattern Search**:
   - **Global exploration**: Linear inertia-decay PSO ($w: 0.9 \to 0.4$, $c_1 = c_2 = 1.5$, $v_{\max} = 0.25$, swarm size $12$).
   - **Local exploitation on stagnation**: When `gbest` stalls for 2 iterations, opportunistic coordinate Pattern Search probes $\pm \max(\delta, \text{unit\_step}_j)$ so discrete parameters always step by at least 1 valid grid increment. Improvements are **Lamarckian-reinjected** into the swarm, followed by a short final polish.
   - **Ablations**: `pso_ls_stagnation` removes the final polish; `pso_final_polish` removes stagnation-triggered search. This separates the contribution of each local-search phase from pure PSO and the full hybrid.
3. **Strict Anti-Data-Leakage & Fair Budget Protocol**:
   - Every dataset wraps preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) inside scikit-learn `Pipeline`s fit per CV fold.
   - The Formula 1 dataset (`scripts/prepare_data.py` from `f1db`) uses strictly pre-race `.shift(1)` rolling features (aggregating constructor stats per race before shifting to prevent teammate leakage), expanding-window validation on 2021–2023, and a **chronological 2024 test split**.
   - Evaluation memoization accelerates CPU time while **still counting every candidate against `max_evals`**.
   - Each experiment records its seed list, protocol, Python/dependency versions, and SHA-256 checksums of the input CSVs in `runs.json`.

---

## Quickstart

```bash
# 1. Install dependencies with uv
uv sync --all-extras

# 2. (Optional) Re-download and regenerate offline CSVs in data/
uv run pso-hpo prepare-data

# 3. Run a single HPO comparison run
uv run pso-hpo run --dataset vehicle --method hybrid --max-evals 60 --seed 0

# 4. Recreate the short exploratory campaign (the shipped revised results)
uv run pso-hpo benchmark --quick \
  --methods random pso pso_ls_stagnation pso_final_polish hybrid optuna \
  --n-jobs 6 --out-dir results/revised
uv run pso-hpo plot --results-dir results/revised

# 5. For stronger inference, run 30 seeds and 120 calls in a NEW directory (long-running)
uv run pso-hpo benchmark \
  --methods random pso pso_ls_stagnation pso_final_polish hybrid optuna \
  --max-evals 120 --runs 30 --n-jobs 6 --out-dir results/extended_30
uv run pso-hpo plot --results-dir results/extended_30

# 6. Explore saved results (no model training or prediction)
uv run streamlit run app.py

# 7. Run the automated test suite & linter
uv run pytest -v
uv run ruff check .

# 8. Rebuild report/rapport.pdf and report/report_en.pdf (needs pandoc + Chrome)
./scripts/build_report.sh
```

## Démo de soutenance

1. Dans **Ablation PSO · 10 graines · 120 appels**, ouvrez **Vehicle Silhouettes** : expliquez les paliers de la
   courbe et le budget commun. Activez **Inspecter les recherches locales**, graine `0` :
   la première intervention se termine à l’évaluation 48 et réduit l’erreur de validation,
   tandis que la suivante ne l’améliore pas. Sur le test réservé, l’hybride gagne **5,53 points**
   face au MLP de référence ; ne confondez pas cette comparaison avec celle face au PSO seul.
2. Passez à **Formule 1** : le test 2024 contredit le classement suggéré par le gain en validation
   historique de l’hybride face au MLP de référence. Expliquez pourquoi ce test n’a pas servi au réglage.
3. Consultez les tests appariés et la figure **Diversité de l’essaim et recherche locale**.
   L’application lit uniquement les fichiers enregistrés : aucun entraînement, aucune prédiction
   ni aucun téléchargement de données ne sont lancés.

## Repository Structure

```text
├── app.py                     # Streamlit : exploration des résultats enregistrés
├── data/                      # Offline-ready automotive & F1 CSV datasets
├── scripts/prepare_data.py    # Data download & anti-leakage F1 feature engineering
├── scripts/build_report.sh    # Markdown report + AI annex -> PDF (pandoc + headless Chrome)
├── src/pso_hpo/
│   ├── search_space.py        # [0, 1]^d <-> log/discrete hyperparameter decoding
│   ├── datasets.py            # Offline loaders, splits & scikit-learn Pipelines
│   ├── evaluation.py          # CV objective Z(x), memoized cache & X_test eval
│   ├── optimizers.py          # PSO ablations, Hybrid PSO+LS, Random Search, Optuna TPE
│   ├── benchmark.py           # Parallel multi-seed runner & Wilcoxon significance tests
│   ├── plots.py               # Matplotlib figure generation
│   └── cli.py                 # `pso-hpo` CLI entry point
├── tests/                     # Unit & integration tests (Sphere/Rastrigin, budget, anti-leakage)
├── results/                   # Initial benchmark, pilot, and 10-run ablation
├── report/                    # French & English academic reports, AI annexes, defense guide
└── soutenance/                # Beamer defense presentation (soutenance.tex / .pdf)
```
