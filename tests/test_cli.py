"""Tests for CLI module."""

from __future__ import annotations

from click.testing import CliRunner

from fl_qlora_collaborative_training.cli import main


class TestCLI:
    """Tests for Click CLI commands."""

    def test_help(self) -> None:
        """--help should succeed."""
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Federated QLoRA" in result.output

    def test_run_help(self) -> None:
        """run --help should succeed."""
        runner = CliRunner()
        result = runner.invoke(main, ["run", "--help"])
        assert result.exit_code == 0
        assert "--n-orgs" in result.output

    def test_analyze_help(self) -> None:
        """analyze --help should succeed."""
        runner = CliRunner()
        result = runner.invoke(main, ["analyze", "--help"])
        assert result.exit_code == 0
        assert "--experiment" in result.output

    def test_report_help(self) -> None:
        """report --help should succeed."""
        runner = CliRunner()
        result = runner.invoke(main, ["report", "--help"])
        assert result.exit_code == 0
