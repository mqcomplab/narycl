from typer.testing import CliRunner
from narycl.cli import app

runner = CliRunner()


def test_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "Usage: root" in result.output
    for cmd in [
        "zplot",
        "dist-prop-corr",
        "dist-ged-corr",
        "mut",
        "autoenc",
        "midpoint-groups",
        "midpoint",
        "dscreate",
        "dsmerge",
        "dsmut",
        "dssplit",
        "train",
    ]:
        result = runner.invoke(app, [cmd, "--help"])
        assert result.exit_code == 0, result.output
        assert f"Usage: root {cmd}" in result.output
