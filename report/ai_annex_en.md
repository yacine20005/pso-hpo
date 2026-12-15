# Appendix B — Statement on the use of artificial intelligence

In accordance with the project brief (*Optimisation et Théorie de la Décision*, Master 1 CSSD, Université Paris 8, p. 1), this appendix transparently details the use of artificial intelligence tools during this project.

## 1. Tool used

- **Tool**: Google Antigravity (development and planning assistant based on the Gemini model).
- **Tool**: GitHub Copilot (Copilot SDK in VS Code), used to revise the code, application, experiments, and French and English reports.

## 2. Parts concerned and nature of use

| Part of the project | Nature of use | Student's role (verification & decisions) |
| :--- | :--- | :--- |
| **Scoping & architecture** | Interactive discussion of technical choices (normalized representation $[0, 1]^d$, choice of the `MLPClassifier` model, selection of the 3 automotive and F1 datasets). | Defining the objectives, selecting topic 11, choosing the automotive / F1 theme, validating the memetic scheme and the experimental budget (`120` evaluations × `10` runs). |
| **Modeling & Python implementation** | Assisted generation and structuring of the `src/pso_hpo/*.py` modules, the `app.py` interface, the `scripts/prepare_data.py` script and the `tests/*.py` tests. | Code review, checking the F1 rolling features and splits, running the tests and the `ruff` linter. |
| **Experiments & figures** | Writing the parallel runner `benchmark.py` and the `matplotlib` scripts in `plots.py`. | Actually running all benchmarks (`4 × 10 × 120` evaluations per dataset), checking every figure produced in `results/summary.csv` and `results/wilcoxon.csv`, and visually inspecting the plots. |
| **Writing the report & README** | Structuring the academic outline and Markdown / PDF formatting. | Line-by-line verification of consistency between tables, figures, mathematical formulas and measured results. |

## 3. Main prompts used

1. *Exploration of the Optimization courses (PSO, Simulated Annealing, Tabu Search, Gradient) and ML, then analysis of the requirements and grading scheme of Project 11.*
2. *Step-by-step design of the architecture (normalized logarithmic/discrete space, choice of real-world automotive/motorsport datasets without temporal leakage, memetic PSO + Pattern Search hybridization, fair protocol with a constant evaluation budget, and comparison with Optuna TPE).*
3. *Modular implementation without over-engineering, convergence tests on 5D Sphere / 5D Rastrigin, multi-seed benchmark and summary of results.*

## 4. Verification and responsibility

- Numerical results come from local campaigns recorded in `results/`, `results/revised/` and `results/extended/`.
- The unit and integration tests (`pytest`) check, among other things, bound decoding, the absence of temporal leakage in the F1 data, strict budget accounting and per-seed reproducibility.
- The student takes full responsibility for the technical content, methodological choices and interpretation of the results.
