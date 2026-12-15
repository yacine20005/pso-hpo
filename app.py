"""Explore the saved benchmark and run an HPO comparison on local data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from pso_hpo.datasets import DatasetName, load_dataset
from pso_hpo.evaluation import HPOObjective, evaluate_default_baseline, evaluate_on_test
from pso_hpo.optimizers import OPTIMIZERS, OptimizationResult, run_hybrid_pso_ls, run_pso
from pso_hpo.search_space import MLP_SEARCH_SPACE

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DATASETS: dict[DatasetName, str] = {
    "vehicle": "Vehicle Silhouettes",
    "car": "Car Evaluation",
    "f1": "Formule 1",
}
PROTOCOL: dict[DatasetName, str] = {
    "vehicle": "UCI · 4 classes · séparation stratifiée 80/20 · validation croisée à 5 plis",
    "car": "UCI · 4 classes · séparation stratifiée 80/20 · validation croisée à 5 plis",
    "f1": "Top 10 en course · test temporel sur 2024",
}
METHODS = {
    "random": "Aléatoire",
    "pso": "PSO seul",
    "pso_ls_stagnation": "PSO + LS à stagnation",
    "pso_final_polish": "PSO + polissage final",
    "hybrid": "PSO hybride",
    "optuna": "Optuna TPE",
    "baseline": "MLP de référence",
}
LINE_STYLES = {
    "random": ("#626262", "dashed", 2),
    "pso": ("#202020", "solid", 2),
    "pso_ls_stagnation": ("#A35D00", "dashed", 2),
    "pso_final_polish": ("#7A5195", "dashed", 2),
    "hybrid": ("#1D5FBF", "solid", 3),
    "optuna": ("#737373", [8, 3, 2, 3], 2),
    "baseline": ("#565656", "dotted", 1.5),
}


@dataclass
class LiveRun:
    dataset: DatasetName
    budget: int
    seed: int
    baseline: dict[str, float]
    results: list[OptimizationResult]
    table: pd.DataFrame


@st.cache_data(show_spinner=False, max_entries=12)
def recorded_runs(runs_path: Path, modified_ns: int) -> pd.DataFrame:
    runs = json.loads(runs_path.read_text(encoding="utf-8"))["runs"]
    return pd.DataFrame(runs, columns=["method", "seed", "eval_history", "local_search_events"])


def mean_histories(runs: pd.DataFrame) -> dict[str, list[float]]:
    return {
        str(method): pd.DataFrame(group["eval_history"].tolist()).mean().tolist()
        for method, group in runs.groupby("method", sort=False)
    }


def convergence_chart(
    histories: dict[str, list[float]],
    baseline_error: float,
    *,
    key: str,
    local_events: pd.DataFrame | None = None,
) -> None:
    histories = {**histories, "baseline": [baseline_error] * max(map(len, histories.values()))}
    table = pd.DataFrame({METHODS[m]: pd.Series(values) for m, values in histories.items()})
    table.insert(0, "Évaluation", table.index + 1)
    series = []
    for method in histories:
        color, style, width = LINE_STYLES[method]
        line = {
            "type": "line",
            "name": METHODS[method],
            "encode": {"x": "Évaluation", "y": METHODS[method]},
            "showSymbol": False,
            "step": "end",
            "itemStyle": {"color": color},
            "lineStyle": {"width": width, "type": style},
        }
        if method == "hybrid" and local_events is not None and not local_events.empty:
            line["markPoint"] = {
                "symbol": "diamond",
                "symbolSize": 10,
                "label": {"show": False},
                "data": [
                    {"name": "Fin de recherche locale", "coord": [eval_idx, score]}
                    for eval_idx, score in zip(
                        local_events["eval_idx"], local_events["score_after"], strict=True
                    )
                ],
            }
        series.append(line)
    st.echarts_chart(
        {
            "animation": False,
            "dataset": {"source": table},
            "grid": {"left": 52, "right": 22, "top": 45, "bottom": 45},
            "legend": {"type": "scroll", "top": 4},
            "tooltip": {"trigger": "axis", "confine": True, "valueFormatter": "%.4f"},
            "xAxis": {
                "type": "value", "min": 1, "minInterval": 1, "splitNumber": 4,
                "name": "Évaluations", "nameLocation": "middle", "nameGap": 26,
                "splitLine": {"show": False},
            },
            "yAxis": {"type": "value", "scale": True, "splitNumber": 4},
            "series": series,
        },
        height=290,
        renderer="svg",
        key=key,
        alt="Meilleure erreur de validation atteinte selon le nombre d’évaluations. "
        "Une courbe plus basse indique une meilleure configuration. "
        "La ligne pointillée représente le MLP de référence sans optimisation."
        + (" Les losanges indiquent la fin des recherches locales."
           if local_events is not None and not local_events.empty else ""),
    )


st.set_page_config(page_title="PSO-HPO | Banc d’essai", page_icon=":material/monitoring:",
                   layout="wide")
st.session_state.setdefault("live_run", None)
st.title("PSO-HPO · Banc d’essai")
st.caption("Sujet 11 · PSO hybride et recherche locale pour régler un réseau de neurones")

benchmark, live = st.tabs(["Résultats enregistrés", "Démo en direct"])

with benchmark:
    result_sets = {"Benchmark initial": RESULTS_DIR}
    revised_dir = RESULTS_DIR / "revised"
    revised_summary_path = revised_dir / "summary.csv"
    if revised_summary_path.is_file():
        revised_summary = pd.read_csv(revised_summary_path)
        expected_methods = {
            "random", "pso", "pso_ls_stagnation", "pso_final_polish", "hybrid", "optuna"
        }
        revised_complete = (
            set(revised_summary["dataset"]) == set(DATASETS)
            and set(revised_summary["method"]) == expected_methods
            and revised_summary["n_runs"].nunique() == 1
        )
    else:
        revised_complete = False
    if revised_complete:
        n_revised_runs = int(revised_summary["n_runs"].iloc[0])
        result_sets[
            f"Validation temporelle + ablation · pilote {n_revised_runs} graines"
        ] = revised_dir
    campaign_name = st.selectbox(
        "Campagne de résultats",
        list(result_sets),
        index=len(result_sets) - 1,
        key="benchmark_campaign",
    )
    active_results_dir = result_sets[campaign_name]
    summary_path = active_results_dir / "summary.csv"
    if not summary_path.is_file():
        st.warning("Benchmark absent. Lancez `uv run pso-hpo benchmark` pour l’enregistrer.")
    else:
        summary = pd.read_csv(summary_path)
        ds_view = st.selectbox("Jeu de données du benchmark", list(DATASETS),
                               format_func=DATASETS.__getitem__, key="bench_ds_view")
        dataset_summary = summary.loc[summary["dataset"] == ds_view]
        if dataset_summary.empty:
            st.warning("Aucun résultat enregistré pour ce jeu de données.")
        else:
            row = dataset_summary.iloc[0]
            cv_strategy = str(row.get("cv_strategy", "stratified_random"))
            cv_description = (
                "validation chronologique expansive"
                if cv_strategy == "expanding_window_year"
                else "validation stratifiée"
            )
            st.caption(
                f"{PROTOCOL[ds_view]} · {row['n_runs']} répétitions par méthode · "
                f"{row['max_evals']} appels max par répétition · {cv_description}"
            )
            if row["n_runs"] < 10:
                st.info(
                    f"Pilote exploratoire : {int(row['n_runs'])} graines donnent une première "
                    "comparaison, pas une conclusion statistique robuste."
                )
            if row["max_evals"] <= 30 and "pso_ls_stagnation" in dataset_summary["method"].values:
                st.warning(
                    "Avec 30 appels, l’essaim n’a que 14 évaluations après son initialisation "
                    "de 12 particules : pas assez pour atteindre le déclenchement par stagnation. "
                    "Ce pilote compare surtout le polissage final."
                )
            st.subheader("Convergence à budget égal")
            st.caption("Meilleure erreur de validation (1 − exactitude), moyennée sur les "
                       "répétitions · plus bas = mieux")
            runs_path = active_results_dir / ds_view / "runs.json"
            if runs_path.is_file():
                runs = recorded_runs(runs_path, runs_path.stat().st_mtime_ns)
                convergence_chart(mean_histories(runs), 1 - row["baseline_val_acc"],
                                  key="benchmark_curve")
            else:
                runs = pd.DataFrame()
                st.warning("Les historiques par évaluation sont absents pour ce jeu de données.")

            hybrid = dataset_summary.loc[dataset_summary["method"] == "hybrid"]
            if not hybrid.empty:
                result = hybrid.iloc[0]
                delta = (result["mean_test_acc"] - result["baseline_test_acc"]) * 100
                with st.container(horizontal=True, gap="large"):
                    st.metric("Hybride · test moyen", f"{result['mean_test_acc']:.2%}",
                              delta=f"{delta:+.2f} pts vs MLP", delta_color="off")
                    st.metric("MLP de référence · test", f"{result['baseline_test_acc']:.2%}")
                    st.metric("Hybride · durée moyenne", f"{result['mean_time_s']:.1f} s")
            if ds_view == "f1":
                st.caption("Le test 2024 évalue la généralisation sur une saison future ; "
                           "chaque pli de validation entraîne uniquement sur des saisons antérieures.")

            columns = {
                "method": "Méthode",
                "mean_val_acc": "Exactitude CV moyenne (%)",
                "mean_test_acc": "Exactitude test moyenne (%)",
                "std_test_acc": "Écart-type test (pts)",
                "mean_time_s": "Temps moyen (s)",
                "mean_n_evals": "Appels moyens",
                "mean_unique_evals": "Configurations uniques",
            }
            visible_columns = [column for column in columns if column in dataset_summary]
            comparison = dataset_summary.loc[:, visible_columns].copy()
            comparison["method"] = comparison["method"].map(METHODS)
            for column in ("mean_val_acc", "mean_test_acc", "std_test_acc"):
                comparison[column] *= 100
            st.dataframe(comparison.rename(columns=columns).round(2), hide_index=True,
                         alt="Compare les méthodes sur la validation, le test, la stabilité "
                             "et le temps d’optimisation.")

            if (
                not runs.empty
                and "hybrid" in runs["method"].values
                and st.toggle("Inspecter les recherches locales", key="inspect_local_search")
            ):
                seeds = sorted(runs.loc[runs["method"] == "hybrid", "seed"].unique())
                trace_seed = st.selectbox("Graine enregistrée", seeds, key="trace_seed")
                trace = runs.loc[runs["seed"] == trace_seed]
                events = pd.DataFrame(
                    trace.loc[trace["method"] == "hybrid", "local_search_events"].iloc[0]
                )
                st.subheader("Où la recherche locale intervient")
                st.caption("Trajectoires d’une seule répétition, sans moyenne. "
                           "Les losanges marquent la fin des recherches locales.")
                convergence_chart(
                    dict(zip(trace["method"], trace["eval_history"], strict=True)),
                    1 - row["baseline_val_acc"], key="seed_curve", local_events=events,
                )
                if events.empty:
                    st.info("Aucune recherche locale n’a été enregistrée pour cette graine.")
                else:
                    events["phase"] = events["phase"].map({
                        "memetic": "Après stagnation", "final_polish": "Affinage final",
                    })
                    st.dataframe(
                        events.drop(columns="improved").rename(columns={
                            "eval_idx": "Fin à l’évaluation",
                            "phase": "Phase",
                            "score_before": "Erreur avant",
                            "score_after": "Erreur après",
                            "evals_used": "Évaluations consommées",
                        }).round(5),
                        hide_index=True,
                        alt="Erreurs avant et après chaque recherche locale de l’hybride.",
                    )

            with st.expander("Tests statistiques et figures", icon=":material/analytics:"):
                wilcoxon_path = active_results_dir / "wilcoxon.csv"
                if wilcoxon_path.is_file():
                    stats = pd.read_csv(wilcoxon_path)
                    st.caption(
                        "Différence de précision CV hybride − concurrent, IC bootstrap à 95 % "
                        "et Wilcoxon apparié par graine. Les p-valeurs de Holm sont corrigées "
                        "sur toutes les comparaisons de la campagne."
                    )
                    stat_columns = [
                        column for column in (
                            "comparison",
                            "n_pairs",
                            "hybrid_minus_other_accuracy_pp",
                            "delta_accuracy_ci95_low_pp",
                            "delta_accuracy_ci95_high_pp",
                            "p_value",
                            "holm_p_value",
                        )
                        if column in stats
                    ]
                    visible_stats = stats.loc[stats["dataset"] == ds_view, stat_columns].copy()
                    visible_stats["comparison"] = visible_stats["comparison"].str.removeprefix(
                        "hybrid_vs_"
                    ).map(METHODS)
                    st.dataframe(
                        visible_stats.rename(columns={
                            "comparison": "Hybride vs",
                            "n_pairs": "Paires",
                            "hybrid_minus_other_accuracy_pp": "Écart précision (pts)",
                            "delta_accuracy_ci95_low_pp": "IC 95 % bas",
                            "delta_accuracy_ci95_high_pp": "IC 95 % haut",
                            "p_value": "p nominale",
                            "holm_p_value": "p corrigée Holm",
                        })
                        .round(5),
                        hide_index=True,
                        alt="Valeurs p exploratoires pour l’hybride face aux autres optimiseurs.",
                    )
                figure_labels = {
                    f"convergence_{ds_view}.png": "Convergence moyenne et dispersion des répétitions",
                    f"exploration_exploitation_{ds_view}.png": "Diversité de l’essaim et recherche locale",
                    f"landscape_{ds_view}.png": "Paysage de validation dans l’espace de recherche",
                    "boxplots_comparison.png": "Distribution des erreurs finales par méthode",
                    "test_generalization.png": "Comparaison entre validation et test pour les trois jeux",
                }
                figure = st.selectbox("Figure du rapport", list(figure_labels),
                                      format_func=figure_labels.__getitem__, key="bench_figure")
                path = active_results_dir / "figures" / figure
                if path.is_file():
                    st.image(str(path), width="stretch", alt=figure_labels[figure])
                else:
                    st.warning("Figure absente. Relancez `uv run pso-hpo plot`.")

with live:
    st.header("Comparer les optimiseurs")
    st.caption("Chaque méthode reçoit le même budget et utilise les mêmes plis de validation.")
    with st.form("live_settings", enter_to_submit=False):
        setup, budget = st.columns(2)
        with setup:
            ds_name = st.selectbox("Jeu de données de la démo", list(DATASETS),
                                   format_func=DATASETS.__getitem__, key="live_dataset")
            selected = st.multiselect("Méthodes", list(OPTIMIZERS),
                                      default=["random", "pso", "hybrid"],
                                      format_func=METHODS.__getitem__, key="live_methods")
        with budget:
            max_evals = st.slider("Budget par méthode", 20, 120, 20, step=4, key="live_budget")
            seed = st.number_input("Graine", min_value=0, max_value=999, value=0, step=1,
                                   key="live_seed")
        with st.expander("Paramètres de l’essaim"):
            n_particles = st.slider("Nombre de particules", 6, 20, 10, step=2)
            w_max = st.slider("Inertie initiale", 0.6, 1.0, 0.9, step=0.05)
            w_min = st.slider("Inertie finale", 0.1, 0.6, 0.4, step=0.05)
            patience = st.slider("Itérations sans progrès avant la recherche locale", 1, 5, 2)
        run_clicked = st.form_submit_button("Lancer la comparaison", type="primary",
                                            icon=":material/play_arrow:", key="live_submit")

    if run_clicked:
        if not selected:
            st.error("Sélectionnez au moins une méthode.")
        else:
            with st.spinner("Évaluation du MLP de référence…"):
                bundle = load_dataset(ds_name, data_dir=ROOT / "data")
                baseline = evaluate_default_baseline(bundle)
            results: list[OptimizationResult] = []
            test_rows = []
            progress = st.progress(0.0, text="Optimisation en cours")
            for idx, method in enumerate(selected):
                with st.spinner(f"{METHODS[method]} : entraînement et validation…"):
                    obj = HPOObjective(bundle, MLP_SEARCH_SPACE)
                    common = {"max_evals": max_evals, "seed": int(seed)}
                    if method == "hybrid":
                        result = run_hybrid_pso_ls(
                            obj, MLP_SEARCH_SPACE, **common, n_particles=n_particles,
                            w_max=w_max, w_min=w_min, stagnation_patience=patience,
                        )
                    elif method == "pso":
                        result = run_pso(
                            obj, MLP_SEARCH_SPACE, **common, n_particles=n_particles,
                            w_max=w_max, w_min=w_min,
                        )
                    elif method in ("pso_ls_stagnation", "pso_final_polish"):
                        result = OPTIMIZERS[method](
                            obj, MLP_SEARCH_SPACE, **common, n_particles=n_particles,
                            w_max=w_max, w_min=w_min,
                        )
                    else:
                        result = OPTIMIZERS[method](obj, MLP_SEARCH_SPACE, **common)
                    test = evaluate_on_test(bundle, result.best_params)
                    results.append(result)
                    test_rows.append({
                        "Méthode": METHODS[method],
                        "Exactitude CV (%)": (1 - result.best_score) * 100,
                        "Exactitude test (%)": test["test_accuracy"] * 100,
                        "Configurations uniques": f"{result.unique_evals}/{result.n_evals}",
                        "Temps (s)": result.elapsed_s,
                        **result.best_params,
                    })
                progress.progress((idx + 1) / len(selected))
            progress.empty()
            st.session_state["live_run"] = LiveRun(
                ds_name, max_evals, int(seed), baseline, results, pd.DataFrame(test_rows)
            )

    finished: LiveRun | None = st.session_state["live_run"]
    if finished is None:
        st.caption("Pour commencer, comparez les trois méthodes obligatoires avec le budget de 20. "
                   "Pour voir les trajectoires complètes, ouvrez les résultats enregistrés.")
    else:
        st.subheader(f"Dernière exécution · {DATASETS[finished.dataset]}")
        st.caption(f"{finished.budget} évaluations par méthode · graine {finished.seed} · "
                   "meilleure erreur de validation (1 − exactitude)")
        convergence_chart({r.method: r.eval_history for r in finished.results},
                          finished.baseline["val_error"], key="live_curve")
        st.caption(f"MLP de référence : {finished.baseline['val_accuracy']:.2%} en validation · "
                   f"{finished.baseline['test_accuracy']:.2%} sur le test réservé.")
        st.dataframe(finished.table.round(4), hide_index=True,
                     alt="Scores, durée et hyperparamètres des configurations sélectionnées "
                         "pendant la dernière exécution.")
