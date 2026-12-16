from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_benchmark_filter_updates_convergence_and_holdout_metrics() -> None:
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    app.selectbox(key="benchmark_campaign").select("Benchmark initial").run()
    assert not app.exception
    assert [metric.value for metric in app.metric[:2]] == ["84.35%", "78.82%"]

    app.selectbox(key="bench_ds_view").select("f1").run()

    assert not app.exception
    assert [metric.value for metric in app.metric[:2]] == ["84.09%", "84.97%"]
    chart = app.echarts_chart[0]
    source = chart.spec["dataset"]["source"]
    assert len(chart.datasets[source["name"]]) == 120


def test_local_search_trace_marks_the_end_of_each_intervention() -> None:
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.selectbox(key="benchmark_campaign").select("Benchmark initial").run()
    app.toggle(key="inspect_local_search").set_value(True).run()

    assert not app.exception
    marks = next(s["markPoint"] for s in app.echarts_chart[1].spec["series"] if "markPoint" in s)
    assert [point["coord"][0] for point in marks["data"]] == [48, 84, 120]
    assert app.dataframe[1].value["Fin à l’évaluation"].tolist() == [48, 84, 120]


def test_extended_campaign_uses_saved_results_without_training(monkeypatch) -> None:
    from sklearn.neural_network import MLPClassifier

    def forbidden(*args, **kwargs):
        raise AssertionError("The results viewer must not train or predict")

    monkeypatch.setattr(MLPClassifier, "fit", forbidden)
    monkeypatch.setattr(MLPClassifier, "predict", forbidden)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    campaign = "Ablation PSO · 10 graines · 120 appels"
    assert campaign in app.selectbox(key="benchmark_campaign").options
    app.selectbox(key="benchmark_campaign").select(campaign).run()
    app.selectbox(key="bench_ds_view").select("f1").run()
    app.toggle(key="inspect_local_search").set_value(True).run()

    assert not app.exception
    assert [metric.value for metric in app.metric[:2]] == ["84.20%", "84.97%"]
    assert len(app.dataframe[0].value) == 4
    assert "Après stagnation" in app.dataframe[1].value["Phase"].values
    assert any("validation chronologique expansive" in item.value for item in app.caption)
    assert not app.button


def test_revised_campaign_shows_chronological_f1_ablation() -> None:
    revised = APP.parent / "results" / "revised" / "summary.csv"
    if not revised.is_file():
        pytest.skip("The revised benchmark has not been generated.")
    summary = pd.read_csv(revised)
    if (
        set(summary["dataset"]) != {"vehicle", "car", "f1"}
        or summary["n_runs"].nunique() != 1
        or set(summary["method"]) != {
            "random",
            "pso",
            "pso_ls_stagnation",
            "pso_final_polish",
            "hybrid",
            "optuna",
        }
    ):
        pytest.skip("The revised benchmark is still running.")

    app = AppTest.from_file(str(APP), default_timeout=20).run()
    campaign = next(
        option for option in app.selectbox(key="benchmark_campaign").options
        if option.startswith("Validation temporelle + ablation")
    )
    app.selectbox(key="benchmark_campaign").select(campaign).run()
    app.selectbox(key="bench_ds_view").select("f1").run()

    assert not app.exception
    methods = set(app.dataframe[0].value["Méthode"])
    assert {"PSO + LS à stagnation", "PSO + polissage final"} <= methods
    assert any("validation chronologique expansive" in item.value for item in app.caption)


def test_local_search_table_shows_improvement_and_expander_has_stats_and_figures() -> None:
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.selectbox(key="benchmark_campaign").select("Benchmark initial").run()
    app.toggle(key="inspect_local_search").set_value(True).run()

    assert not app.exception
    ls_df = app.dataframe[1].value
    assert "Amélioration" in ls_df.columns
    assert set(ls_df["Amélioration"]) <= {"Oui", "Non"}

    # Check statistical table inside expander includes accuracy difference and figures.
    stats_df = app.dataframe[2].value
    assert "Écart précision (pts)" in stats_df.columns

    # Switch seed to 9, then switch to 3-seed pilot without index/key errors.
    app.selectbox(key="trace_seed").select(9).run()
    assert not app.exception
    pilot = next(
        option for option in app.selectbox(key="benchmark_campaign").options
        if option.startswith("Validation temporelle + ablation")
    )
    app.selectbox(key="benchmark_campaign").select(pilot).run()
    assert not app.exception
    assert any(
        "14 évaluations au total" in item.value for item in app.warning
    )
