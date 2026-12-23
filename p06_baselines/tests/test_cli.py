"""Every command parses, has a handler, and fails with a sentence."""
import pytest

from p06_baselines import bakeoff, reproduce
from p06_baselines.__main__ import build_parser, handler_for, main

COMMANDS = list(build_parser()._subparsers._group_actions[0].choices)


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_help_and_a_handler(command, capsys):
    assert callable(handler_for(command))
    with pytest.raises(SystemExit) as stop:
        build_parser().parse_args([command, "--help"])
    assert stop.value.code == 0


def test_every_reproduce_step_parses():
    for steps in reproduce.STAGES.values():
        for argv in steps:
            build_parser().parse_args(argv)


def test_missing_results_say_what_to_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bakeoff, "OUTPUT_DIR", tmp_path)
    assert main(["gap"]) == 1
    assert "reproduce" in capsys.readouterr().err
