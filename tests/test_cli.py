"""Tests for the CLI helpers. No API calls."""

from job_agent.cli import read_paste


def fake_input(*lines):
    """An input() replacement that returns the given lines one by one."""
    remaining = iter(lines)
    return lambda: next(remaining)


def test_paste_keeps_all_lines_until_end():
    read_line = fake_input("How well does this job fit me?", "", "Requirements:", "- Python", "/end")
    assert read_paste(read_line) == "How well does this job fit me?\n\nRequirements:\n- Python"


def test_paste_end_line_may_have_spaces():
    assert read_paste(fake_input("Python developer", "  /end  ")) == "Python developer"


def test_empty_paste_returns_empty_text():
    assert read_paste(fake_input("", "/end")) == ""
