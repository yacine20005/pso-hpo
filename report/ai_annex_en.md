# Appendix — Statement on the use of artificial intelligence

In accordance with the project brief (*Optimisation et Théorie de la Décision*, Master 1 CSSD, Université Paris 8, *Projet.pdf*, p. 1), this appendix transparently details the use of artificial intelligence tools during this project.

## 1. Tools used

- **Google Antigravity** (development and planning assistant based on Gemini; exact numeric model version not exposed by the interface, used in December 2026): methodological scoping, Python implementation, automated tests, statistical analysis, structured report writing, and multi-agent critical review.
- **GitHub Copilot** (editor-integrated assistant, used in December 2026): synthesis of local sources and support in preparing the defense slides (`soutenance/soutenance.tex`).

## 2. Parts concerned and nature of use

| Report section / Project part | Nature of use | Student's role (verification & decisions) |
| :--- | :--- | :--- |
| **§1 & References (literature review)** | Assistance with literature search, structuring references (PSO, Hooke-Jeeves, memetic PSO, TPE, statistical tests), and verifying access dates. | Selecting relevant references, reviewing course materials, and validating citations. |
| **§2 (mathematical modeling)** | Formulating the normalized space $[0, 1]^d$, PSO equations, memetic *Pattern Search* scheme, and pseudocode. | Selecting `MLPClassifier`, validating log/discrete encodings, and checking every equation line-by-line against the code. |
| **§3 (`src/pso_hpo/*.py`, `app.py`, `scripts/`, `tests/`)** | Assisted generation and structuring of the Python modules, Streamlit viewer, helper scripts, and test suite. | Full code review, auditing F1 rolling features and splits against *data leakage*, and running the `94` collected `pytest` cases and `ruff` linter. |
| **§4 (experiments & plots)** | Writing the parallel runner `benchmark.py` and `matplotlib` plotting scripts in `plots.py`. | Actually running all campaigns (`results/`, `results/revised/`, `results/extended/`), verifying every reported number, and inspecting the generated figures. |
| **§5 & §6 (analysis, conclusion & defense)** | Support for statistical diagnostics (power under ties, F1 2024 regime shift), structuring the PDF reports, `README.md`, and Beamer slides (`soutenance/`). | Honest interpretation of results, verifying statistical bounds, and preparing oral defense explanations. |

## 3. Main prompts used and retained outputs

1. *"Analyze the requirements and grading rubric of Project 11 in `Projet.pdf` (pp. 1, 9–10, 12–13) alongside our optimization course materials (PSO, gradient descent, metaheuristics)."* → Retained output: selection of the 5 `MLPClassifier` hyperparameters and a constant-budget evaluation protocol.
2. *"Design a modular Python package (`pso-hpo`) with a normalized log/discrete $[0, 1]^5$ space, three real-world datasets without temporal leakage, memetic PSO + Pattern Search hybridization, and comparison against Random Search and Optuna TPE."* → Verified output: `src/pso_hpo/` modules and `scripts/prepare_data.py` with `.shift(1)` lag and constructor aggregation before shifting.
3. *"Audit the F1 experimental protocol and PSO ablation: verify there is no CV leakage and design a reproducible 120-call ablation campaign."* → Verified output: expanding chronological validation (`2021`–`2023`) and `pso_ls_stagnation` / `pso_final_polish` ablations stored in `results/revised/` and `results/extended/`.
4. *"Build a read-only Streamlit viewer (`app.py`) and Beamer slide deck (`soutenance/soutenance.tex`) strictly grounded in the archived CSV/JSON files."* → Verified output: zero-training viewer enforced by `test_app.py` and slides grounded in measured data.
5. *"Run a multi-agent critical review of code, statistics, reports, and defense materials to fix inconsistencies before submission."* → Verified output: temporal CV guards, expanded unit tests, F1 2024 regime-shift quantification, and synchronized FR/EN reports.

## 4. Verification and responsibility

- All numerical results reported come exclusively from local runs recorded in `results/`, `results/revised/`, and `results/extended/` (`summary.csv`, `wilcoxon.csv`, and `*/runs.json`).
- The `94` collected automated tests (`uv run pytest -v`) verify bound decoding, absence of temporal leakage on F1 data, strict budget accounting, CLI validation, and per-seed determinism; `uv run ruff check .` verifies code hygiene.
- The student takes full responsibility for the technical content, methodological choices, and oral defense of the results.
