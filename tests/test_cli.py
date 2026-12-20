"""Tests for the CLI helpers. No API calls."""

from job_agent import database
from job_agent.cli import read_paste, show_jobs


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


def test_jobs_command_shows_the_saved_jobs():
    database.save_job("Backend Developer", "Example", status="applied")
    database.save_job("QA Engineer", "Other Ltd")

    assert "Backend Developer" in show_jobs("/jobs")
    assert "QA Engineer" not in show_jobs("/jobs applied")


def test_jobs_command_with_an_unknown_status():
    assert "Unknown status 'hired'" in show_jobs("/jobs hired")
