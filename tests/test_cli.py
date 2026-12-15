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
