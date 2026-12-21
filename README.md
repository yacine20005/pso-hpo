# PSO-HPO

**A reproducible benchmark for memetic hyperparameter optimization**

PSO-HPO combines Particle Swarm Optimization (PSO) with adaptive pattern search to tune machine-learning models under a strict, equal evaluation budget. Built as a complete Python project, it compares:

- Random Search
- Standard linear inertia-decay PSO
- PSO with stagnation-triggered local search
- PSO with final local polishing
- Full memetic hybrid PSO + pattern search
- Optuna TPE

The project includes a tested Python package, command-line interface, parallel benchmark runner, Matplotlib reporting pipeline, and an interactive Streamlit dashboard.

## Why this project stands out

- **Research implementation, not a notebook-only experiment:** modular search-space, objective, optimizer, benchmark, reporting, and CLI layers.
- **Fair comparisons:** identical datasets, seeds, cross-validation folds, preprocessing pipelines, and maximum evaluation budgets.
- **Leakage-aware evaluation:** preprocessing is fitted inside each cross-validation fold; F1 features use race-shifted and chronological validation protocols.
- **Mixed hyperparameter handling:** normalized continuous and discrete parameters, logarithmic decoding, and valid grid-aligned local moves.
- **Reproducibility by design:** seed tracking, dependency metadata, run manifests, cached evaluations, and SHA-256 dataset checksums.
- **Empirical ablations:** separate stagnation-triggered local search and final polishing to expose the contribution of each component.

---

## Results at a glance

The main benchmark used **120 evaluation calls and 10 runs per method** on three tabular datasets. Results are exploratory rather than definitive: the 10-run sample is useful for benchmarking and ablation analysis, but it is not sufficient to establish statistical superiority.

| Dataset | Default MLP test accuracy | Random | Pure PSO | **Hybrid PSO + local search** | Optuna TPE |
|---|---:|---:|---:|---:|---:|
| UCI Vehicle Silhouettes | 78.82% | 83.59% | 83.94% | **84.35%** | 82.47% |
| UCI Car Evaluation | 97.40% | **100.00%** | **100.00%** | 99.94% | 99.91% |
| Formula 1, 2024 hold-out | **84.97%** | 83.95% | 84.18% | 84.09% | 84.32% |

Reported values are mean test accuracy across 10 runs. Full results and protocol details are in [`results/`](results/) and the [English technical report](report/report_en.pdf).

### Key takeaways

- **Vehicle Silhouettes:** the hybrid reached 84.35% test accuracy, about **5.53 percentage points above** the default MLP baseline.
- **Car Evaluation:** all search methods saturated at high accuracy; differences were small and not evidence of a general winner.
- **Formula 1:** the 2024 chronological hold-out exposed a temporal regime shift. The default MLP performed best, illustrating why validation-only rankings must not be interpreted as guaranteed generalization.
- **Engineering trade-off:** the initial campaign measured PSO-HPO at roughly 61–64 seconds per run, with caching and training costs not isolated as separate contributors.

### PSO ablation

The completed four-variant ablation separates two local-search phases:

| Dataset | Pure PSO | Stagnation local search | Final polish | **Full hybrid** |
|---|---:|---:|---:|---:|
| Vehicle test accuracy | 83.94% | 84.65% | 83.47% | **84.35%** |
| Car test accuracy | **100.00%** | 99.97% | **100.00%** | 99.94% |
| Formula 1 test accuracy | **84.38%** | 84.15% | 84.34% | 84.20% |

Stagnation-triggered search fired in 10/10 Vehicle runs and 8/10 runs on Car and Formula 1. All paired Holm-adjusted p-values in this sample were 1.0, so no statistical superiority or equivalence is claimed. The full experimental protocol is documented in the reports.

<p align="center">
  <img src="results/figures/convergence_vehicle.png" width="48%" alt="Convergence on the Vehicle Silhouettes dataset" />
  <img src="results/figures/exploration_exploitation_f1.png" width="48%" alt="Exploration versus exploitation on Formula 1" />
</p>

<p align="center">
  <img src="results/figures/boxplots_comparison.png" width="96%" alt="Validation error distributions across datasets" />
</p>

---

## How it works

### 1. Normalized mixed search space

Every candidate is a vector in `[0, 1]^d`. The search space decodes it into:

- `learning_rate_init` — logarithmic scale from `10^-4` to `10^-1`
- `alpha` — logarithmic scale from `10^-5` to `10^-1`
- `n_layers` — discrete values from 1 to 3
- `n_neurons` — grid of 16, 24, …, 128
- `batch_size` — grid of 16, 32, …, 256

This keeps continuous and discrete parameters in one model-agnostic optimization interface.

### 2. PSO plus memetic local search

The implementation uses linear inertia decay, configurable cognitive/social coefficients, particle velocity limits, and a strict global evaluation count.

When the global best stalls for two iterations, an adaptive coordinate pattern search explores meaningful `+/-` moves. Discrete dimensions receive a minimum step corresponding to one valid grid increment. Successful moves are **Lamarckian reinjected** back into the swarm, followed by a short final polish.

Two ablation variants isolate the stagnation search and final-polish components.

### 3. Leakage-safe evaluation

- Vehicle and Car are split 80/20 with stratified train/test partitions.
- Their cross-validation uses stratified folds.
- The Formula 1 data uses a chronological expanding-window CV setup and a 2024 test season.
- Preprocessing and imputation are fitted inside each pipeline/fold rather than on the full dataset.
- Formula 1 features are race-shifted and aggregate constructor information before the temporal hold-out.

### 4. Reproducible experiments

Each run records:

- Seeds and selected method
- Evaluation budget
- Search trace and local-search events
- Package and Python environment
- Dataset SHA-256 checksums
- Runtime and reproducible experiment configuration

Evaluation memoization avoids retraining duplicate configurations while every candidate still counts toward the configured budget.

---

## Quick start

### Requirements

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/)

### Install

```bash
git clone https://github.com/yacine20005/pso-hpo.git
cd pso-hpo
uv sync --all-extras
```

### Run one optimization

```bash
uv run pso-hpo run \
  --dataset vehicle \
  --method hybrid \
  --max-evals 60 \
  --seed 0
```

Available datasets: `vehicle`, `car`, `f1`

Available methods: `random`, `pso`, `pso_ls_stagnation`, `pso_final_polish`, `hybrid`, `optuna`

### Run a quick benchmark

```bash
uv run pso-hpo benchmark --quick \
  --methods random pso pso_ls_stagnation pso_final_polish hybrid optuna \
  --n-jobs 6 \
  --out-dir results/revised
```

The quick preset runs 30 calls across 3 seeds. For a stronger campaign:

```bash
uv run pso-hpo benchmark \
  --methods random pso pso_ls_stagnation pso_final_polish hybrid optuna \
  --max-evals 120 \
  --runs 30 \
  --n-jobs 6 \
  --out-dir results/extended_30
```

Generate the figures from saved benchmark results:

```bash
uv run pso-hpo plot --results-dir results/extended
```

### Explore results in the dashboard

```bash
uv run streamlit run app.py
```

The dashboard loads only saved JSON and CSV results. It does not train models, download data, or make predictions.

### Prepare offline datasets

```bash
uv run pso-hpo prepare-data
```

This downloads and regenerates the included offline CSV inputs. The project also contains prepared data so benchmark runs can work after installation.

---

## Quality checks

```bash
uv run pytest -v
uv run ruff check .
```

The tests cover search-space decoding, optimizer budgets, local-search behavior, anti-leakage pipelines, CLI output, benchmarks, and Streamlit result handling.

---

## Repository structure

```text
app.py                     # Streamlit results dashboard
data/                      # Offline vehicle, car, and Formula 1 CSV data
scripts/prepare_data.py    # Dataset download and Formula 1 feature preparation
scripts/build_report.sh    # French/English report build pipeline
src/pso_hpo/
├── search_space.py        # Normalized mixed continuous/discrete search space
├── datasets.py            # Data loading, splits, and anti-leakage pipelines
├── evaluation.py          # Cross-validation objective and test evaluation
├── optimizers.py          # Random, PSO, pattern search, hybrid, and Optuna
├── benchmark.py           # Parallel benchmark and statistical reporting
├── plots.py               # Matplotlib visualizations
└── cli.py                 # pso-hpo command-line interface
tests/                     # Unit and integration test suite
results/                   # Benchmark JSON, summaries, and figures
report/                    # French and English academic reports
soutenance/                # Defense presentation
```

## Reports

- [English technical report](report/report_en.pdf)
- [Rapport en français](report/rapport.pdf)
- [AI usage annex](report/annexe_ia.md)

## Technologies

`Python` · `NumPy` · `SciPy` · `pandas` · `scikit-learn` · `Optuna` · `Matplotlib` · `Streamlit` · `pytest` · `Ruff` · `uv`
