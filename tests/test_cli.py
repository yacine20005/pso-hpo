"""Tests for early CLI rejection of invalid optimizer arguments."""

import pytest

from pso_hpo import cli


@pytest.mark.parametrize("command", ["run", "benchmark"])
@pytest.mark.parametrize(("flag", "value"), [("--max-evals", "0"), ("--n-particles", "-1")])
def test_rejects_invalid_optimizer_arguments(
    command: str, flag: str, value: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def unexpected_work(*args, **kwargs):
        pytest.fail("invalid arguments should be rejected before starting an experiment")

    monkeypatch.setattr(cli, "load_dataset", unexpected_work)
    monkeypatch.setattr(cli, "run_benchmark", unexpected_work)

    with pytest.raises(SystemExit) as exc:
        cli.main([command, flag, value])

    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert f"pso-hpo {command}: error: {flag} must be greater than 0" in stderr


@pytest.mark.parametrize("method", ["pso_ls_stagnation", "pso_final_polish"])
def test_run_rejects_nonpositive_particles_for_pso_ablations(
    method: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def unexpected_work(*args, **kwargs):
        pytest.fail("invalid arguments should be rejected before starting an experiment")

    monkeypatch.setattr(cli, "load_dataset", unexpected_work)
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--method", method, "--n-particles", "-1"])

    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert "pso-hpo run: error: --n-particles must be greater than 0" in stderr


@pytest.mark.parametrize(
    ("flag", "value", "expected"),
    [
        ("--runs", "0", "--runs must be greater than 0"),
        ("--n-jobs", "0", "--n-jobs must not be 0"),
    ],
)
def test_benchmark_rejects_invalid_runs_and_jobs(
    flag: str, value: str, expected: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def unexpected_work(*args, **kwargs):
        pytest.fail("invalid arguments should be rejected before starting a benchmark")

    monkeypatch.setattr(cli, "run_benchmark", unexpected_work)
    with pytest.raises(SystemExit) as exc:
        cli.main(["benchmark", flag, value])

    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert expected in stderr
