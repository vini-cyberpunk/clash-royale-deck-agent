"""Smoke tests ensuring every Typer CLI in scripts/*.py evaluates --help cleanly."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
_TORCH_SCRIPTS = frozenset({"train_synergy_net.py"})
_SCRIPT_NAMES = sorted(path.name for path in _SCRIPTS_DIR.glob("*.py"))


@pytest.mark.parametrize("script_name", _SCRIPT_NAMES)
def test_script_cli_help_succeeds(script_name: str) -> None:
    if script_name in _TORCH_SCRIPTS:
        pytest.importorskip("torch")

    module_name = f"cli_help_test_{script_name.removesuffix('.py')}"
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPTS_DIR / script_name)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    runner = CliRunner()
    result = runner.invoke(module.app, ["--help"])
    assert result.exit_code == 0, f"{script_name} --help failed:\n{result.output}"
    assert "Usage:" in result.output
