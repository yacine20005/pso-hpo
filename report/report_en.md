# Hyperparameter Optimization of a Neural Network with a Hybrid PSO – Local Search Method

**Université Paris 8 — UFR MITSIC — ITN Department — Master 1 CSSD**  
**Course: Optimization and Decision Theory — Project no. 11**  
**Student: Yacine HAMADOUCHE**  
**Deliverable: automatic hyperparameter optimization tool (`pso-hpo`)**

This report addresses topic 11: tuning hyperparameters with PSO and local search (*Projet.pdf*, pp. 9–10). The protocol follows the general criteria on pp. 12–13: best solution and mean, runtime, convergence, stability, and exploration/exploitation, compared under identical conditions.

---

## 1. Introduction and literature review

### 1.1 Context and problem statement

The performance of a machine learning model, in particular a **Multi-Layer Perceptron** (MLP), depends heavily on its **hyperparameters** (learning rate, $L_2$ regularization, depth, layer width, mini-batch size). Unlike the internal weights learned by backpropagation, these hyperparameters must be set *before* training.

Mathematically, Hyperparameter Optimization (HPO) is a hard problem for three main reasons (directly related to the course on *Gradient Descent and Least Squares*):

1. **Non-differentiable black-box objective**: generalization quality measured by cross-validation has no analytical gradient with respect to the hyperparameters;
2. **Mixed, heterogeneous space**: it combines continuous variables on a logarithmic scale (a learning rate spanning several orders of magnitude) and discrete integer variables (number of layers, neurons per layer);
3. **Expensive evaluations**: each objective call requires a full cross-validation over several folds, which imposes a **strict, limited evaluation budget**.

### 1.2 State of the art of the compared methods

- **Random Search (Bergstra & Bengio, 2012)**: instead of discretizing a regular grid (*Grid Search*, which suffers from the curse of dimensionality), uniform (or log-uniform) sampling explores the most influential dimensions more efficiently, but does not exploit the history of past evaluations.
- **Particle Swarm Optimization (PSO — Kennedy & Eberhart, 1995; Shi & Eberhart, 1998)**: a population-based metaheuristic inspired by collective motion. A decreasing inertia weight is intended to favor exploration early on and convergence toward the best regions later. Clerc & Kennedy (2002) study swarm stability and propose a constriction variant.
- **Coordinate local search (*Pattern Search* / *Hooke-Jeeves*, 1961)**: a derivative-free exploitation method that probes each coordinate in turn with an adaptive step ($\pm \delta$) and halves the step ($\delta \leftarrow \delta / 2$) when no improvement is found. Unlike continuous gradient methods or Nelder-Mead, it naturally handles discrete steps.
- **Memetic hybridization (Moscato, 1989; Petalas et al., 2007; Lorenzo et al., 2017)**: combining a global population-based metaheuristic (PSO) with local refinement of the current best solution (*Lamarckian* reinjection into the swarm, Petalas et al., 2007) aims to speed up the exploitation of promising regions; Lorenzo et al. (2017) apply PSO directly to neural network hyperparameter selection.
- **Bayesian optimization with a *Tree-structured Parzen Estimator* (TPE — Bergstra et al., 2011; Optuna — Akiba et al., 2019)**: the current industry reference for sequential HPO, which probabilistically models promising regions from the history of trials. The ML pipeline builds on `scikit-learn` (Pedregosa et al., 2011), and paired comparisons use the Wilcoxon (1945) signed-rank test with Holm (1979) sequential adjustment.

---

## 2. Mathematical modeling

### 2.1 Decision variables and normalized encoding $[0, 1]^d$

The five hyperparameters tuned for the `MLPClassifier` model cover exactly the variables requested in the assignment:

| Index $j$ | Hyperparameter | Type | Real domain $\Omega_j$ | Decoding $\phi_j(u_j)$ from $u_j \in [0, 1]$ |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `learning_rate_init` ($\eta$) | Continuous log | $[10^{-4},\; 10^{-1}]$ | $10^{-4 + 3 u_1}$ |
| 2 | `alpha` ($\alpha$) | Continuous log | $[10^{-5},\; 10^{-1}]$ | $10^{-5 + 4 u_2}$ |
| 3 | `n_layers` ($L$) | Integer (step $1$) | $\{1, 2, 3\}$ | $\text{clip}\big(\text{round}(1 + 2 u_3),\, 1,\, 3\big)$ |
| 4 | `n_neurons` ($H$) | Integer (step $8$) | $\{16, 24, \dots, 128\}$ | $\text{clip}\big(16 + 8\,\text{round}((112 u_4)/8),\, 16,\, 128\big)$ |
| 5 | `batch_size` ($B$) | Integer (step $16$) | $\{16, 32, \dots, 256\}$ | $\text{clip}\big(16 + 16\,\text{round}((240 u_5)/16),\, 16,\, 256\big)$ |

The feasible solution space is the mixed Cartesian product $\Omega = \Omega_1 \times \Omega_2 \times \Omega_3 \times \Omega_4 \times \Omega_5$. Moving particles in the normalized hypercube $u \in [0, 1]^5$ solves two problems: PSO velocities are isotropic across variables with different orders of magnitude, and the logarithmic scale on $\eta$ and $\alpha$ gives $[10^{-4}, 10^{-3}]$ as much search volume as $[10^{-2}, 10^{-1}]$. Note a minor half-cell rounding effect from `round`: for $L$, the middle value $2$ spans $[0.25, 0.75]$ (50% of the volume) versus 25% each for $1$ and $3$, and endpoint values of $H$ and $B$ span half-intervals. The evaluation cache key also rounds decoded floats $\eta$ and $\alpha$ to 6 significant digits (`:.6g`).

### 2.2 Objective function and constraints

The optimization problem is formulated with bound, discrete-grid, and budget constraints:

$$\min_{u \in [0, 1]^5} Z(u) = 1 - \frac{1}{K} \sum_{k=1}^{K} \text{Accuracy}_{\text{val}}^{(k)}\big(\phi(u)\big)$$

subject to $\phi(u) \in \Omega$, $N_{\text{eval}} \le B_{\max}$ (with $B_{\max} = 120$, cache hits included), and a per-fold effective batch-size safety cap $B_{\text{eff}} = \min\big(B, \max(16, \lfloor 0.9\,n_{\text{train,fold}}\rfloor)\big)$ (inactive on our three datasets where $n_{\text{train,fold}} \ge 540$). The $K$ folds are built exclusively from $X_{\text{train}}$ according to each dataset's protocol: stratified folds for Vehicle and Car, expanding chronological windows for F1 in the revised pilot and ablation study. A fixed evaluation seed (`eval_seed = 42`) makes $Z(u)$ deterministic for a given configuration. The test set $X_{\text{test}}$ stays strictly isolated until the final evaluation.

### 2.3 PSO equations and hybrid memetic scheme

At initialization ($t = 0$), each particle $i \in \{1, \dots, N\}$ is drawn with $X_i^{(0)} \sim \mathcal{U}([0,1]^5)$ and initial velocity $V_i^{(0)} \sim \mathcal{U}([-v_{\max}/2,\, v_{\max}/2]^5) = \mathcal{U}([-0.125,\, 0.125]^5)$, with $P_i \leftarrow X_i^{(0)}$ and $P_g \leftarrow \arg\min_i Z(X_i^{(0)})$. At each iteration $t$, each particle updates its velocity $V_i$ and position $X_i \in [0, 1]^5$ as follows:

$$V_i^{(t+1)} = \text{clip}\Big( w(t) V_i^{(t)} + c_1 r_1 \odot \big(P_i - X_i^{(t)}\big) + c_2 r_2 \odot \big(P_g - X_i^{(t)}\big),\; -v_{\max},\; v_{\max} \Big)$$

$$X_i^{(t+1)} = \text{clip}\big(X_i^{(t)} + V_i^{(t+1)},\; 0,\; 1\big), \qquad w(t) = w_{\max} - (w_{\max} - w_{\min})\frac{\text{evals}}{\text{max\_evals}}$$

where $r_1, r_2 \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}([0, 1]^5)$ are drawn per particle and iteration, $\odot$ denotes the Hadamard product, $P_i$ is particle $i$'s personal best (updated whenever $Z(X_i^{(t+1)}) < Z(P_i)$), and $P_g$ is the swarm global best. An absorbing boundary condition zeros any velocity component crossing $[0, 1]$: $V_{i,j}^{(t+1)} \leftarrow 0$ if $X_{i,j}^{(t)} + V_{i,j}^{(t+1)} \notin [0, 1]$. Hyperparameters are $N = 12$, $w_{\max} = 0.9 \to w_{\min} = 0.4$ (linear decay of Shi & Eberhart, 1998; in practice $w$ starts at $0.85$ on the first loop after the 12 initial evaluations and reaches $\approx 0.47\text{--}0.50$ before polishing), $c_1 = c_2 = 1.5$ ($c_1 + c_2 = 3 < 4$, within the stability region of Clerc & Kennedy, 2002), and $v_{\max} = 0.25$ (25% of the normalized domain). Particles are evaluated sequentially, so any improvement of $P_g$ is immediately visible to subsequent particles.

In the **hybrid memetic algorithm (`Hybrid PSO + Pattern Search`)**, the terminal polishing budget is reserved up front as $B_{\text{polish}} = \min\big(16, \max(0, \text{max\_evals} - n_p)\big)$ and the main loop receives $B_{\text{main}} = \text{max\_evals} - B_{\text{polish}}$:

1. **Stagnation trigger**: if $P_g$ fails to improve by at least $10^{-12}$ for `stagnation_patience = 2` consecutive iterations and budget remains in $B_{\text{main}}$, a *Pattern Search* (budget at most `12` evaluations, initial step $\delta = 0.08$, stopping threshold `min_step = 0.01`) probes around $P_g$ using a random permutation of coordinates and random direction order $\{+1, -1\}$. The normalized step is $\max(\delta, \text{step\_unit}_j)$, where $\text{step\_unit}_j = 0$ for continuous variables and $\text{step\_unit}_j = \Delta_j / (b_j - a_j)$ for discrete ones ($0.5$ for $L$, $1/14 \approx 0.0714$ for $H$, $1/15 \approx 0.0667$ for $B$). Zero-movement proposals after clamping ($|\tilde{u}_j - u_j| < 10^{-12}$) are skipped without cost; strict *first-improvement* moves are accepted immediately, and $\delta \leftarrow \delta / 2$ only after a full cycle without improvement. `stagnation_count` resets to zero after every trigger, even when no improvement occurs.
2. **Lamarckian reinjection**: if local search improves $P_g$ by at least $10^{-12}$, the refined solution replaces the particle with the worst personal best $Z(P_i)$ (position and $P_i$ updated, velocity reset to $0$).
3. **Final polish**: on the remaining budget $\text{max\_evals} - \text{evals}$ (up to `16` calls), a final local search ($\delta_{\text{init}} = 0.04$, `min_step = 0.005`) refines $P_g$.

```text
Algorithm 1 — Hybrid PSO + Pattern Search (total budget max_evals)
  Reserve B_polish = min(16, max(0, max_evals - n_p)); B_main = max_evals - B_polish
  Initialize X_i ~ U([0,1]^d), V_i ~ U([-v_max/2, v_max/2]^d); evaluate and set P_i, P_g
  stagnation_count <- 0
  While evals < B_main:
    w <- w_max - (w_max - w_min) * (evals / max_evals)
    For i = 1..n_p (while evals < B_main):
      Update V_i, X_i (clip [0,1] + zero out-of-bounds velocity components)
      Evaluate Z(X_i); update P_i and P_g
    If gain(P_g) >= 1e-12: stagnation_count <- 0  else: stagnation_count <- stagnation_count + 1
    If stagnation_count >= 2 and evals < B_main:
      u_ref, z_ref <- PatternSearch(P_g, max_local=min(12, B_main - evals), delta=0.08, min_step=0.01)
      If z_ref < Z(P_g) - 1e-12: reinject u_ref into worst particle (V <- 0)
      stagnation_count <- 0
  If evals < max_evals:
    PatternSearch(P_g, max_local=max_evals - evals, delta=0.04, min_step=0.005)
```

---

## 3. Datasets and software architecture

### 3.1 Three real-world automotive and motorsport instances

To evaluate the optimizer on varied, concrete (non-trivial) landscapes, three public datasets were prepared offline in `data/`:

| Instance | Source | Size | Features | Target & split | CV ($K$) |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`vehicle`** | UCI Statlog *Vehicle Silhouettes* (OpenML #54) | 846 × 18 | Numerical (2D geometry) | 4 classes (*bus, saab, opel, van*), stratified 80/20 split (676 / 170) | 5 |
| **`car`** | UCI *Car Evaluation* (OpenML #21) | 1,728 × 6 | Categorical (one-hot encoding) | 4 classes (*unacc, acc, good, vgood*), stratified 80/20 split (1,382 / 346) | 5 |
| **`f1`** | `f1db` archives (Formula 1, hybrid era 2018–2024) | 2,979 × 14 | Features available before the race | Top-10 finish (1,490 / 1,489), **temporal split**: 2018–2023 (2,500) / 2024 (479) | 3 |

On the **`f1`** dataset, particular care was taken to prevent *data leakage*: all historical driver form statistics (`driver_rolling5_points`, `driver_rolling5_pos`, `driver_rolling5_dnf_rate`, `driver_circuit_avg_pos`) and constructor statistics (`constructor_rolling5_points`, `constructor_rolling5_dnf_rate`) are computed strictly with a `.shift(1)` time lag after chronological sorting (and, for constructors, aggregation per race before shifting, so that a driver never sees their teammate's performance in the current race). Internal validation is also chronological: three expanding windows train on 2018–2020 and validate on 2021, train through 2021 and validate on 2022, and train through 2022 and validate on 2023.

The 2024 test simulates race-by-race predictions: results from races already run may feed the history of later races, without retraining the model. Chronological CV reduces the gap between tuning and testing: no training fold contains a season later than its validation season.

### 3.2 Leakage prevention and code architecture

The `MLPClassifier` (`max_iter=100`, `tol=1e-3`, `n_iter_no_change=8`, `early_stopping=False`) is wrapped in a scikit-learn `Pipeline` whose preprocessing is fitted inside each fold: `SimpleImputer` then `StandardScaler` for `vehicle` and `f1`, `OneHotEncoder` for `car`.

The repository is organized in a modular, minimal way under `src/pso_hpo/`:

- `search_space.py`: parameter specification and normalized decoding $[0, 1]^d \to \Omega$;
- `datasets.py`: offline loaders, leakage-safe splits and pipeline construction;
- `evaluation.py`: CV evaluation, memoized cache (preserving strict budget accounting) and final test on $X_{\text{test}}$;
- `optimizers.py`: NumPy implementations of `Random Search`, `PSO`, `Pattern Search`, `Hybrid PSO+LS` and its two ablation variants (`pso_ls_stagnation`, `pso_final_polish`), plus the `Optuna TPE` wrapper;
- `benchmark.py`: parallel multi-seed execution (`joblib`), statistics and paired Wilcoxon tests;
- `plots.py`, `cli.py` and `app.py`: Matplotlib visualization, the `pso-hpo` command-line interface and a Streamlit viewer for saved results, without model training.

---

## 4. Experimental protocol and results

This section presents the initial campaign, the revised pilot and the 120-call ablation study. The `results/`, `results/revised/` and `results/extended/` directories hold these three campaigns respectively. F1 scores from the initial and revised campaigns are not directly comparable because their folds differ; the pilot also has a smaller budget.

### 4.1 Initial campaign — protocol

The initial campaign compares **Random Search**, **PSO**, **Hybrid PSO + Pattern Search** and **Optuna (TPE)**:

- **Common ceiling**: `120` calls to the objective function $Z(u)$ per run; every cache hit also consumes a call.
- **Repetitions**: ten seeds (`0..9`) per method and dataset.
- **Baseline**: `MLPClassifier` with default values, evaluated once per dataset.
- **Tests**: two-sided Wilcoxon signed-rank test paired by seed; p-values in this campaign are nominal, without multiple-comparison correction.

The F1 folds in this campaign were stratified and shuffled over 2018–2023. The revised pilot (§4.4) and the 120-call ablation study (§4.5) fix this with expanding chronological windows and add the ablations. The initial campaign also used `n_jobs = -2` (vs `10` in the ablation) and a lighter CSV schema (`summary.csv` omits `cv_strategy` and `mean_n_evals`; `wilcoxon.csv` omits `holm_p_value` and bootstrap CIs); finally, final `X_test` evaluation and the baseline MLP use a single `random_state = 42` on one test split.

### 4.2 Performance summary

"Best CV acc." is the maximum of the ten final CV scores, while "Mean CV acc." is their mean. The convergence AUC is the mean of the running best errors over evaluations and seeds (lower = lower error curve). Time is the optimization time, excluding final retraining and testing. For the baseline MLP, a single CV score is reported and the test score is not a mean.

| Dataset | Method | Best CV acc. | Mean CV acc. ± std | AUC ($\downarrow$) | Mean `X_test` acc. ± std | Mean time (s) | Unique evals |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vehicle`** | *Default MLP* | — | 79.29% | — | 78.82% | — | — |
| | Random Search | 85.35% | 84.67 ± 0.45% | 0.1566 | 83.59 ± 2.81% | 65.5 s | 120.0 |
| | PSO | 85.50% | 84.97 ± 0.36% | 0.1549 | 83.94 ± 1.86% | 73.3 s | 120.0 |
| | **Hybrid PSO+LS** | **85.65%** | **85.21 ± 0.41%** | **0.1537** | **84.35 ± 2.42%** | **64.1 s** | **103.3** |
| | Optuna (TPE) | 85.35% | 85.03 ± 0.18% | 0.1557 | 82.47 ± 2.49% | 68.9 s | 120.0 |
| **`car`** | *Default MLP* | — | 95.37% | — | 97.40% | — | — |
| | Random Search | 99.93% | 99.70 ± 0.13% | 0.0046 | **100.00 ± 0.00%** | 89.0 s | 120.0 |
| | PSO | **100.00%** | **99.85 ± 0.08%** | **0.0034** | **100.00 ± 0.00%** | 67.2 s | 120.0 |
| | **Hybrid PSO+LS** | **100.00%** | 99.82 ± 0.11% | 0.0035 | 99.94 ± 0.12% | **62.8 s** | **110.0** |
| | Optuna (TPE) | 99.93% | 99.84 ± 0.07% | 0.0038 | 99.91 ± 0.20% | 80.7 s | 120.0 |
| **`f1`** | *Default MLP* | — | 77.12% | — | **84.97%** | — | — |
| | Random Search | 77.56% | 77.30 ± 0.19% | 0.2291 | 83.95 ± 0.65% | 104.5 s | 120.0 |
| | PSO | 77.76% | **77.59 ± 0.16%** | 0.2279 | 84.18 ± 0.35% | 68.7 s | 120.0 |
| | **Hybrid PSO+LS** | **77.84%** | 77.51 ± 0.18% | 0.2281 | 84.09 ± 0.31% | **61.2 s** | **110.2** |
| | Optuna (TPE) | **77.84%** | 77.56 ± 0.26% | **0.2274** | 84.32 ± 0.40% | 70.4 s | 120.0 |

To account for class imbalance on `car` (class counts 1,210 / 384 / 69 / 65), `runs.json` also records **`test_f1_macro`**: on `car`, the default MLP scores `93.93%`, versus `100.00 ± 0.00%` for pure PSO, `99.71 ± 0.65%` for the hybrid, and `99.75 ± 0.52%` for Optuna; on `vehicle`, the hybrid rises from `78.57%` (default) to `84.27 ± 2.45%` (`84.51 ± 2.17%` for `pso_ls_stagnation`).

### 4.3 Paired Wilcoxon tests (`Hybrid PSO+LS` vs competitors)

| Dataset | Comparison | Hybrid mean error | Competitor mean error | Statistic $W$ | $p$-value | Nominal $p < 0.05$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`vehicle`** | Hybrid vs Random | 0.1479 | 0.1533 | 7.0 | **0.0371** | **Yes** |
| | Hybrid vs PSO | 0.1479 | 0.1503 | 7.0 | 0.1484 | No |
| | Hybrid vs Optuna | 0.1479 | 0.1497 | 16.0 | 0.2754 | No |
| **`car`** | Hybrid vs Random | 0.0018 | 0.0030 | 3.0 | **0.0391** | **Yes** |
| | Hybrid vs PSO | 0.0018 | 0.0015 | 6.0 | 0.4063 | No |
| | Hybrid vs Optuna | 0.0018 | 0.0016 | 9.5 | 0.2656 | No |
| **`f1`** | Hybrid vs Random | 0.2249 | 0.2270 | 9.0 | 0.0645 | No |
| | Hybrid vs PSO | 0.2249 | 0.2241 | 16.0 | 0.4961 | No |
| | Hybrid vs Optuna | 0.2249 | 0.2244 | 22.0 | 0.6250 | No |

The two results below 0.05 are exploratory. After Holm adjustment across the nine comparisons, none remains significant ($p_{\text{Holm}} = 0.334$ vs Random on Vehicle and Car, $0.451$ on F1, and $\ge 0.891$ for all other pairs). A non-significant test does not demonstrate equivalence.

### 4.4 Revised pilot — temporal validation and ablations

To address the limitations above without rerunning a long campaign, a pilot was run with a ceiling of `30` calls and `3` seeds (`0..2`) for six methods. On F1, validation uses expanding windows: train 2018–2020 / validate 2021, train through 2021 / validate 2022, then train through 2022 / validate 2023. The 2024 test is unchanged. For Vehicle and Car, the stratified folds are the same as in the initial campaign.

| Dataset | Method | Mean CV acc. ± std | Mean test acc. ± std | Time (s) | Unique evals / calls |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Vehicle** | Default MLP | 79.29% | 78.82% | — | — |
| | Random Search | 84.22 ± 0.59% | 83.33 ± 0.90% | 17.8 | 30.0 / 30 |
| | PSO | 84.32 ± 0.44% | 83.14 ± 1.22% | 17.2 | 30.0 / 30 |
| | PSO + stagnation LS | 84.32 ± 0.44% | 83.14 ± 1.22% | 17.1 | 30.0 / 30 |
| | PSO + final polish | 84.81 ± 0.74% | 84.51 ± 2.90% | 14.9 | 25.3 / 30 |
| | **Full hybrid** | **84.81 ± 0.74%** | **84.51 ± 2.90%** | **14.9** | **25.3 / 30** |
| | Optuna (TPE) | 84.42 ± 0.34% | 80.78 ± 3.24% | 23.0 | 30.0 / 30 |
| **Car** | Default MLP | 95.37% | 97.40% | — | — |
| | Random Search | 99.40 ± 0.18% | 100.00 ± 0.00% | 23.5 | 30.0 / 30 |
| | PSO | 99.52 ± 0.08% | 100.00 ± 0.00% | 17.0 | 30.0 / 30 |
| | PSO + stagnation LS | 99.52 ± 0.08% | 100.00 ± 0.00% | 16.4 | 30.0 / 30 |
| | PSO + final polish | 99.52 ± 0.04% | 99.90 ± 0.17% | 16.1 | 27.0 / 30 |
| | **Full hybrid** | **99.52 ± 0.04%** | **99.90 ± 0.17%** | **16.5** | **27.0 / 30** |
| | Optuna (TPE) | 99.64 ± 0.07% | 100.00 ± 0.00% | 20.6 | 30.0 / 30 |
| **F1** | Default MLP | 78.11% | **84.97%** | — | — |
| | Random Search | 78.69 ± 0.44% | 83.58 ± 0.43% | 29.8 | 30.0 / 30 |
| | PSO | 78.76 ± 0.31% | 83.79 ± 0.12% | 26.9 | 30.0 / 30 |
| | PSO + stagnation LS | 78.76 ± 0.31% | 83.79 ± 0.12% | 25.9 | 30.0 / 30 |
| | PSO + final polish | 78.76 ± 0.37% | 83.92 ± 0.21% | 18.9 | 27.7 / 30 |
| | **Full hybrid** | **78.76 ± 0.37%** | **83.92 ± 0.21%** | **19.2** | **27.7 / 30** |
| | Optuna (TPE) | 78.81 ± 0.04% | 83.92 ± 0.21% | 18.5 | 30.0 / 30 |

#### Paired comparisons in the pilot

The difference is "hybrid minus competitor" in CV accuracy points; a positive value favors the hybrid. Intervals are 95% paired bootstrap intervals. Holm correction is applied to the campaign's 15 comparisons.

| Dataset | Competitor | Difference (pts) | 95% bootstrap CI | Nominal $p$ | Holm $p$ |
| :--- | :--- | ---: | :---: | ---: | ---: |
| Vehicle | Random | +0.590 | [0.440; 0.740] | 0.250 | 1.000 |
| | PSO | +0.493 | [0.149; 0.740] | 0.250 | 1.000 |
| | PSO + stagnation LS | +0.493 | [0.149; 0.740] | 0.250 | 1.000 |
| | PSO + final polish | 0.000 | [0.000; 0.000] | 1.000 | 1.000 |
| | Optuna | +0.391 | [−0.588; 0.881] | 0.500 | 1.000 |
| Car | Random | +0.120 | [0.000; 0.289] | 0.500 | 1.000 |
| | PSO | 0.000 | [−0.072; 0.072] | 0.750 | 1.000 |
| | PSO + stagnation LS | 0.000 | [−0.072; 0.072] | 0.750 | 1.000 |
| | PSO + final polish | 0.000 | [0.000; 0.000] | 1.000 | 1.000 |
| | Optuna | −0.121 | [−0.145; −0.072] | 0.250 | 1.000 |
| F1 | Random | +0.076 | [0.000; 0.152] | 0.500 | 1.000 |
| | PSO | 0.000 | [−0.076; 0.076] | 1.000 | 1.000 |
| | PSO + stagnation LS | 0.000 | [−0.076; 0.076] | 1.000 | 1.000 |
| | PSO + final polish | 0.000 | [0.000; 0.000] | 1.000 | 1.000 |
| | Optuna | −0.051 | [−0.455; 0.227] | 1.000 | 1.000 |

This pilot **is not statistical evidence**: with $n=3$ seeds, the minimum two-sided Wilcoxon $p$-value is $2/2^3 = 0.250$, and bootstrap draws from only $3^3 = 27$ resamples. (Precision note: the three zeros on `Car` come from rounding `−0.0003 pp`.) With 30 calls, the hybrid PSO's main budget is 14 calls, including 12 for initialization. Stagnation-triggered local search did not fire in any of the nine hybrid runs; the "full hybrid" and "final polish" scores are identical. This short test validates the experimental pipeline, but **cannot estimate the contribution of stagnation-triggered local search**. The following study uses 120 calls.

Traces, dependency versions, seeds, parameters and SHA-256 checksums of the input files are recorded in `results/revised/*/runs.json`.

### 4.5 Ablation study with 120 calls

The `results/extended/` study compares four PSO variants on each of the three datasets, using ten paired seeds (`0..9`) and 120 calls per run, for 120 runs total. F1 uses the pilot's chronological windows and the 2024 test; Vehicle and Car use stratified folds (`pso` and `hybrid` CV/test scores on Vehicle and Car are bit-for-bit identical to the initial campaign). Random Search and Optuna are not part of this campaign. Times were measured with ten parallel jobs (`n_jobs = 10`, explaining the runtime difference with `73.3 s` under `n_jobs = -2` on `vehicle/pso`) and do not isolate the causes of runtime differences.

| Dataset | Method | Mean CV accuracy ± std | Mean test accuracy ± std | Mean time (s) | Mean unique evals |
| :--- | :--- | :---: | :---: | ---: | ---: |
| **Vehicle** | PSO | 84.97 ± 0.36% | 83.94 ± 1.86% | 81.6 | 120.0 |
| | PSO + stagnation LS | 85.19 ± 0.28% | **84.65 ± 2.06%** | 70.2 | 106.1 |
| | PSO + final polish | 85.15 ± 0.41% | 83.47 ± 1.76% | 75.6 | 115.9 |
| | **Full hybrid** | **85.21 ± 0.41%** | 84.35 ± 2.42% | **65.5** | **103.3** |
| **Car** | PSO | 99.85 ± 0.08% | **100.00 ± 0.00%** | 68.0 | 120.0 |
| | PSO + stagnation LS | 99.84 ± 0.10% | 99.97 ± 0.09% | 68.1 | 115.6 |
| | **PSO + final polish** | **99.86 ± 0.07%** | **100.00 ± 0.00%** | 68.2 | 116.2 |
| | Full hybrid | 99.82 ± 0.11% | 99.94 ± 0.12% | **63.5** | **110.0** |
| **F1** | PSO | 79.02 ± 0.26% | **84.38 ± 0.55%** | 66.7 | 120.0 |
| | PSO + stagnation LS | **79.05 ± 0.20%** | 84.15 ± 0.39% | 58.9 | 111.4 |
| | PSO + final polish | 79.02 ± 0.26% | 84.34 ± 0.52% | 63.0 | 115.6 |
| | **Full hybrid** | **79.05 ± 0.19%** | 84.20 ± 0.36% | **56.8** | **108.6** |

The baseline MLP scores 78.82%, 97.40% and 84.97% on the Vehicle, Car and F1 test sets respectively (and macro-F1 `84.97%` on F1, `93.93%` on Car, `78.57%` on Vehicle); it is evaluated once. Stagnation-triggered local search occurs in 10/10 hybrid runs on Vehicle, 8/10 on Car and 8/10 on F1; the same counts apply to the variant without final polish. An intervention does not necessarily improve the solution.

The nine Wilcoxon tests are paired by seed and corrected together with Holm: all adjusted values are **1.0**. Against pure PSO, the hybrid's mean CV differences are +0.236, −0.029 and +0.038 percentage points on Vehicle, Car and F1 respectively (nominal $p$ values: 0.148, 0.406 and 0.625). Crucially, variants sharing identical trajectories up to local triggers yield **2 to 8 exact ties out of 10 seeds** (e.g., `8/10` ties vs `pso_ls_stagnation` on Vehicle and F1, `6/10` on Car, `5/10` vs `pso` on F1), reducing effective non-zero pairs to $n_{\text{eff}} \in \{2, 4, 5, 6, 8\}$. For an exact two-sided Wilcoxon test, $p_{\min} = 2/2^{n_{\text{eff}}}$, giving $p_{\text{Holm,min}} \ge 9 \times (2/2^8) = 0.0703 > 0.05$: **rejecting the null hypothesis after Holm adjustment was mathematically impossible with 10 seeds**. The 95% paired bootstrap intervals are in `results/extended/wilcoxon.csv` (unadjusted for multiple comparisons). **No statistically significant superiority is established**; non-significance does not demonstrate equivalence.

### 4.6 Result visualizations

#### Initial campaign

![Figure 1 — Convergence in the initial campaign on Vehicle Silhouettes](../results/figures/convergence_vehicle.png)

![Figure 2 — Local search and exploration on F1 in the initial campaign (green spans = episodes improving gbest, grey = no gain)](../results/figures/exploration_exploitation_f1.png)

![Figure 3 — Explored 2D landscape (log10 learning rate vs log10 alpha) on Vehicle Silhouettes in the initial campaign](../results/figures/landscape_vehicle.png)

#### Revised pilot

![Figure 4 — Convergence on Vehicle Silhouettes in the 30-call revised pilot](../results/revised/figures/convergence_vehicle.png)

![Figure 5 — Mean generalization on untouched test sets (X_test) in the revised pilot](../results/revised/figures/test_generalization.png)

#### Ablation study with 120 calls

![Figure 6 — Convergence of the four PSO variants on Vehicle (10 seeds, 120 calls)](../results/extended/figures/convergence_vehicle.png)

![Figure 7 — Swarm diversity and local searches on F1 in the ablation study (seed 0)](../results/extended/figures/exploration_exploitation_f1.png)

---

## 5. Analysis and critical discussion

### 5.1 Initial campaign — effectiveness and speed

- **Observed gains, depending on the metric**: in the initial campaign, the hybrid gains 5.53 points of mean test accuracy on `vehicle` and 2.54 on `car` over the baseline MLP. Against Random Search, it lowers the mean CV error on all three datasets; the two nominal p-values below 0.05 do not survive a multiple-comparison correction. On `car`, however, Random Search and pure PSO reach 100% mean test accuracy, versus 99.94% for the hybrid.
- **Measured optimization time and cache-hit self-handicap**: the hybrid has the lowest mean time in this campaign on all three datasets (`64.1 s`, `62.8 s`, `61.2 s`), 41% less than Random Search on `f1`. It computes CV for `103.3` to `110.2` unique configurations on average out of `120` calls (`8–14%` cache hits, up to `29/120` on Vehicle), whereas Random, PSO, and Optuna evaluate `120.0`. Analytically, whenever $\delta < 1/15 \approx 0.0667$ (hence throughout final polishing where $\delta_{\text{init}} = 0.04$), the floor $\max(\delta, \text{step\_unit}_j)$ freezes steps along all three discrete coordinates; since `pattern_search_local` only skips zero-movement proposals rather than previously evaluated cache keys, it revisits identical discrete neighbors (e.g., on `vehicle` seed 0, `11/12` calls of the 2nd memetic episode and `8/16` of final polish are cache hits). This partially confounds runtime savings with fewer real model fits and acts as a **budget self-handicap** that could be eliminated by skipping cached keys.

### 5.2 Exploration / exploitation trade-off

The initial campaign and ablation figures (Figures 1, 2, 3, 6, and 7) illustrate the search dynamics:

- **Exploration**: swarm diversity is measured as $D(t) = \frac{1}{N}\sum_{i=1}^N \|X_i^{(t)} - \bar{X}^{(t)}\|_2$, where $\bar{X}^{(t)} = \frac{1}{N}\sum_{i=1}^N X_i^{(t)}$. On the initial `f1` trace (Figure 2, seed 2), $D(t)$ drops from 0.55 after initialization to 0.25 at the 36th evaluation, then fluctuates. The 2D projection for `vehicle` (Figure 3, seed 0) shows the evaluated points on two axes, without establishing coverage of the five-dimensional space.
- **Exploitation**: the green shaded bands on the `f1` traces (Figures 2 and 7) show the full `[start, end]` span of local search episodes that improved $P_g$ (dashed line at episode end), while grey bands mark non-improving episodes. Across the ten runs per dataset, including final polish, local search improved $P_g$ in **10 / 26** episodes on `vehicle`, **4 / 21** on `car` and **12 / 22** on `f1`.
- **Budget trade-off**: pure PSO performs nine full rounds after initializing 12 particles. In the hybrid, the 16-call reserve leaves at most seven full rounds after initialization, and intermediate local triggers can reduce this further. The benchmark does not measure the effect of this reserve separately.

### 5.3 Critical comparison with Optuna (TPE)

In the initial campaign, under a ceiling of `120` calls:

- In cross-validation, **Hybrid PSO+LS matches or slightly beats Optuna TPE** on `vehicle` (85.21% vs 85.03%, better test generalization `84.35%` vs `82.47%`), while being slightly faster (`64.1 s` vs `68.9 s`).
- Optuna is nevertheless more consistent in CV standard deviation on `vehicle` (± 0.18% vs ± 0.41%) and has the lowest convergence AUC on `f1`. The Wilcoxon comparisons between the hybrid and Optuna do not pass the nominal threshold. The benchmark parallelizes independent runs, not particles: a synchronous PSO variant could evaluate particles in batches, but would change the order in which $P_g$ is updated.

### 5.4 Scientific observation on temporal generalization in Formula 1

In the initial campaign on `f1`, every optimizer improves **mean** CV accuracy over the 77.12% baseline score: their means range from 77.30% (Random Search) to 77.59% (pure PSO). The hybrid reaches 77.51% on average; its best score over ten seeds rounds to 77.84%, like Optuna's. On the 2024 test, the baseline MLP scores **84.97%**, above the means of the optimized models (83.95% to 84.32%).

The 120-call ablation study with chronological validation (§4.5) confirms that this persists even when temporal ordering is respected: the hybrid (`79.05%` CV → `84.20%` 2024 test) and pure PSO (`79.02%` CV → `84.38%` 2024 test) still trail the default MLP (`78.11%` CV → `84.97%` 2024 test). Inspecting `data/f1_points_2018_2024.csv` reveals a clear **2024 distribution shift**: the simple `grid <= 10` heuristic rises from `73.2–78.2%` across 2018–2023 (`74.76%` pooled) to **`83.72%`** in 2024, the `quali_pos`/`target` correlation strengthens from `−0.562` to **`−0.697`**, and missingness in `driver_circuit_avg_pos` drops from `100%` (2018) and `13.4–32.9%` (2019–2023) to **`5.2%`** in 2024. Tuning on 2018–2023 therefore slightly overfits the noisier earlier seasons compared to the simpler default MLP on 2024.

### 5.5 Limitations of the ablation and evaluation

In the 30-call pilot, stagnation search did not trigger and the hybrid matches the final-polish variant. At 120 calls (§4.5), it does trigger, but the `2` to `8` exact ties out of ten seeds make Holm rejection mathematically impossible. Moreover, test evaluation relies on a single seed (`random_state = 42`) and a single test split per dataset (contributing to a test std of `±2.42 pp` on `vehicle`, six times higher than CV std). A 30-seed campaign across multiple splits would be needed to estimate effects precisely.

---

## 6. Conclusion and future work

This project delivers an automatic hyperparameter optimization tool (`pso-hpo`) combining **decreasing-inertia PSO** and **adaptive local search**, evaluated on three datasets. The initial campaign suggests gains over the default MLP but does not establish general superiority over PSO or Optuna. The 120-call, ten-seed ablation uses chronological F1 validation and triggers stagnation search, but none of its nine corrected tests establishes superiority of the hybrid. On F1, the hybrid achieves 84.20% mean accuracy on the 2024 test, compared with 84.97% for the baseline MLP. The three campaigns remain separate.

**Future work**:

1. Extend the ablation to at least 30 seeds and additional datasets to better estimate variability;
2. Extend the F1 evaluation with rolling validation over more seasons while keeping an independent final season;
3. Extend the objective function to a multi-objective setting (*accuracy* vs *inference time / memory footprint* trade-off for embedded automotive systems, via NSGA-II or multi-objective PSO).

---

## References

1. Kennedy, J., & Eberhart, R. (1995). *Particle swarm optimization*. Proceedings of ICNN'95 — International Conference on Neural Networks, pp. 1942–1948.
2. Shi, Y., & Eberhart, R. (1998). *A modified particle swarm optimizer*. IEEE International Conference on Evolutionary Computation, pp. 69–73.
3. Hooke, R., & Jeeves, T. A. (1961). *Direct search solution of numerical and statistical problems*. Journal of the ACM, 8(2), 212–229.
4. Moscato, P. (1989). *On evolution, search, optimization, genetic algorithms and martial arts: Towards memetic algorithms*. Caltech Concurrent Computation Program, Report 826.
5. Bergstra, J., & Bengio, Y. (2012). *Random search for hyper-parameter optimization*. Journal of Machine Learning Research, 13, 281–305.
6. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A next-generation hyperparameter optimization framework*. Proceedings of ACM SIGKDD, pp. 2623–2631.
7. Siebert, J. P. (1987). *Vehicle recognition using rule based methods*. Turing Institute Research Memorandum TIRM-87-018. Dataset: [UCI Statlog Vehicle Silhouettes, OpenML #54](https://www.openml.org/d/54), accessed 7 December 2026.
8. Bohanec, M., & Rajkovic, V. (1988). *Knowledge acquisition and explanation for multi-attribute decision making*. 8th International Workshop on Expert Systems. Dataset: [UCI Car Evaluation, OpenML #21](https://www.openml.org/d/21), accessed 7 December 2026.
9. F1DB project. [*F1DB — Formula 1 Database*](https://github.com/f1db/f1db). Archive `f1db-csv.zip` (latest release) downloaded 7 December 2026; seasons 2018–2024 used.
10. Daachi, B. (2026). *Course materials and lab sessions — Optimization and Decision Theory (PSO, Simulated Annealing, Tabu Search, Genetic Algorithms, Gradient)*. Université Paris 8, Master 1 CSSD.
11. Clerc, M., & Kennedy, J. (2002). *The particle swarm — explosion, stability, and convergence in a multidimensional complex space*. IEEE Transactions on Evolutionary Computation, 6(1), 58–73.
12. Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). *Algorithms for hyper-parameter optimization*. Advances in Neural Information Processing Systems, 24.
13. Petalas, Y. G., Parsopoulos, K. E., & Vrahatis, M. N. (2007). *Memetic particle swarm optimization*. Annals of Operations Research, 156(1), 99–127.
14. Lorenzo, P. R., Nalepa, J., Kawulok, M., Ramos, L. S., & Pastor, J. R. (2017). *Particle swarm optimization for hyper-parameter selection in deep neural networks*. Proceedings of GECCO 2017, pp. 481–488.
15. Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. Official documentation: [scikit-learn MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html), accessed 15 December 2026.
16. Wilcoxon, F. (1945). *Individual comparisons by ranking methods*. Biometrics Bulletin, 1(6), 80–83.
17. Holm, S. (1979). *A simple sequentially rejective multiple test procedure*. Scandinavian Journal of Statistics, 6(2), 65–70.
18. Université Paris 8 (28 November 2026). *Optimisation et Théorie de la Décision — Énoncé de projet* (project brief), `Projet.pdf`, pp. 1, 9–10 and 12–13. Local document accessed 15 December 2026.
