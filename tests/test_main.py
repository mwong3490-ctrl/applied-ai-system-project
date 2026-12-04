"""Tests for the interactive mode in src/main.py. Typed input is replaced by a scripted list."""

import sys
from pathlib import Path

import pytest

# main.py is run as a script from src/, so import it the same way.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main  # noqa: E402


def scripted(*replies):
    """Returns an input() replacement that gives these replies, then raises EOFError."""
    queue = list(replies)
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        if not queue:
            raise EOFError
        return queue.pop(0)

    fake_input.prompts = prompts
    return fake_input


def run(*replies, extra_args=()):
    args = main.parse_args(["--offline", *extra_args])
    fake = scripted(*replies)
    code = main.run_interactive(args, input_fn=fake)
    return code, fake.prompts


def test_complete_question_asks_no_follow_ups(capsys):
    code, prompts = run("some chill lofi for studying", "")
    out = capsys.readouterr().out
    assert code == 0
    assert len(prompts) == 2  # the question, then the empty line that quits
    assert "genre = lofi  |  mood = chill  |  energy = 0.25" in out
    assert "Library Rain" in out


def test_missing_fields_are_asked_for(capsys):
    code, prompts = run("something for tonight", "rock", "intense", "high", "")
    out = capsys.readouterr().out
    assert any("Which one?" in p and "genre" in p for p in prompts)
    assert any("How energetic?" in p for p in prompts)
    assert "genre = rock  |  mood = intense  |  energy = 0.90" in out
    assert "Storm Runner" in out


def test_unknown_answer_is_asked_again(capsys):
    run("something for tonight", "polka", "jazz", "relaxed", "0.3", "")
    out = capsys.readouterr().out
    assert "don't know the genre \"polka\"" in out
    assert "genre = jazz" in out


def test_bad_energy_is_asked_again(capsys):
    run("upbeat pop", "very", "5", "medium", "")
    out = capsys.readouterr().out
    assert out.count("Please type low, medium, high") == 2
    assert "energy = 0.55" in out


def test_skipped_fields_are_not_scored_and_say_so(capsys):
    run("something for tonight", "", "sad", "", "")
    out = capsys.readouterr().out
    assert "Not scoring genre, energy (not given)" in out
    assert "genre = any  |  mood = sad  |  energy = any" in out
    assert "Rainwater Blues" in out


def test_skipping_everything_asks_to_clarify(capsys):
    run("something for tonight", "", "", "", "")
    assert "couldn't tell what kind of song" in capsys.readouterr().out


def test_command_line_overrides_skip_follow_ups(capsys):
    _, prompts = run("something for tonight", "", extra_args=["--genre", "metal", "--mood", "aggressive", "--energy", "0.9"])
    assert len(prompts) == 2
    assert "Iron Tide" in capsys.readouterr().out


def test_too_long_question_is_rejected_and_loop_continues(capsys):
    run("x" * 501, "happy pop with energy 0.8", "")
    out = capsys.readouterr().out
    assert "too long" in out
    assert "Sunrise City" in out


@pytest.mark.parametrize("replies", [(), ("happy pop",)])
def test_ctrl_d_exits_cleanly(replies, capsys):
    code, _ = run(*replies)
    assert code == 0
    assert "Goodbye!" in capsys.readouterr().out
