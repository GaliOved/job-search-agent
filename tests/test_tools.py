"""Tests for the tools. No API calls."""

import pytest

from job_agent import config, tools
from job_agent.tools import ToolError, execute_tool, read_cv

SAMPLE_CV = config.PROJECT_ROOT / "sample_data" / "sample_cv.pdf"


@pytest.fixture
def use_cv(monkeypatch):
    """Point config.CV_PATH at a given file for one test."""

    def use(path):
        monkeypatch.setattr(config, "CV_PATH", path)

    return use


# --- read_cv ----------------------------------------------------------------


def test_read_cv_reads_the_sample_pdf(use_cv):
    use_cv(SAMPLE_CV)
    text = read_cv()
    assert "NOA EXAMPLE" in text
    assert "Python (advanced)" in text


def test_read_cv_reads_a_text_file(use_cv, tmp_path):
    cv = tmp_path / "cv.txt"
    cv.write_text("  Jane Doe\nSkills: Go  \n", encoding="utf-8")
    use_cv(cv)
    assert read_cv() == "Jane Doe\nSkills: Go"


def test_missing_cv_raises_a_clear_error(use_cv, tmp_path):
    use_cv(tmp_path / "missing.pdf")
    with pytest.raises(ToolError, match="not found"):
        read_cv()


def test_error_messages_do_not_reveal_the_home_folder(use_cv):
    use_cv(config.PROJECT_ROOT / "private" / "missing.pdf")
    with pytest.raises(ToolError) as error:
        read_cv()
    assert "private/missing.pdf" in str(error.value)
    assert str(config.PROJECT_ROOT) not in str(error.value)


def test_unsupported_file_type(use_cv, tmp_path):
    cv = tmp_path / "cv.docx"
    cv.write_bytes(b"fake")
    use_cv(cv)
    with pytest.raises(ToolError, match="Unsupported"):
        read_cv()


def test_empty_cv(use_cv, tmp_path):
    cv = tmp_path / "cv.txt"
    cv.write_text("   \n\n", encoding="utf-8")
    use_cv(cv)
    with pytest.raises(ToolError, match="No text found"):
        read_cv()


def test_broken_pdf(use_cv, tmp_path):
    cv = tmp_path / "cv.pdf"
    cv.write_bytes(b"this is not really a PDF")
    use_cv(cv)
    with pytest.raises(ToolError, match="Could not read the PDF"):
        read_cv()


# --- execute_tool -----------------------------------------------------------


def test_execute_tool_runs_read_cv(use_cv):
    use_cv(SAMPLE_CV)
    outcome = execute_tool("read_cv", {})
    assert not outcome.is_error
    assert "NOA EXAMPLE" in outcome.content


def test_unknown_tool_is_an_error_result():
    outcome = execute_tool("apply_for_job", {})
    assert outcome.is_error
    assert "unknown tool" in outcome.content


def test_unexpected_argument_is_rejected_before_running():
    # Claude must not be able to choose which file read_cv opens.
    outcome = execute_tool("read_cv", {"path": "/etc/passwd"})
    assert outcome.is_error
    assert "invalid input" in outcome.content


def test_input_must_be_an_object():
    outcome = execute_tool("read_cv", ["not", "a", "dict"])
    assert outcome.is_error


def test_tool_error_becomes_an_error_result(use_cv, tmp_path):
    use_cv(tmp_path / "missing.pdf")
    outcome = execute_tool("read_cv", {})
    assert outcome.is_error
    assert "not found" in outcome.content


def test_unexpected_crash_becomes_an_error_result(monkeypatch):
    def broken_tool():
        raise RuntimeError("bug")

    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "broken_tool", broken_tool)
    outcome = execute_tool("broken_tool", {})
    assert outcome.is_error
    assert "failed unexpectedly" in outcome.content


def test_long_results_are_cut(monkeypatch):
    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "long_tool", lambda: "x" * 50)
    monkeypatch.setattr(config, "MAX_TOOL_RESULT_CHARS", 10)
    outcome = execute_tool("long_tool", {})
    assert outcome.content.startswith("x" * 10 + "\n[... cut")


def test_every_tool_definition_has_a_function():
    assert {tool["name"] for tool in tools.TOOLS} == set(tools.TOOL_FUNCTIONS)
