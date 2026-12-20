"""Tests for the tools. No API calls."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from anthropic.types import Usage
from pydantic import ValidationError

from job_agent import config, tools
from job_agent.matching import MatchAnalysis, RequirementCheck, compute_score
from job_agent.tools import ToolContext, ToolError, execute_tool, read_cv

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


def test_every_client_tool_has_a_function():
    assert {tool["name"] for tool in tools.CLIENT_TOOLS} == set(tools.TOOL_FUNCTIONS)


def test_server_tools_are_declared_safely():
    by_name = {tool["name"]: tool for tool in tools.SERVER_TOOLS}
    assert set(by_name) == {"web_search", "web_fetch"}
    assert "linkedin.com" in by_name["web_fetch"]["blocked_domains"]
    assert all(tool["allowed_callers"] == ["direct"] for tool in tools.SERVER_TOOLS)
    assert all(tool["max_uses"] >= 1 for tool in tools.SERVER_TOOLS)
    # Search is limited to job boards; Lever is out because its robots.txt blocks Anthropic.
    assert by_name["web_search"]["allowed_domains"] == config.WEB_SEARCH_ALLOWED_DOMAINS
    assert "lever.co" not in config.WEB_SEARCH_ALLOWED_DOMAINS


def test_whole_web_search_has_no_domain_limit(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_ALLOWED_DOMAINS", None)
    assert "allowed_domains" not in tools._web_search_tool()


def test_claude_cannot_set_the_context():
    outcome = execute_tool("read_cv", {"ctx": "fake"})
    assert outcome.is_error
    assert "ctx" in outcome.content


# --- analyze_match (with a fake client: no API calls) ------------------------

JOB = {
    "job_title": "Junior Backend Developer",
    "company": "Example Ltd",
    "job_description": "We are looking for a junior backend developer with Python, "
    "SQL and Docker. Experience with REST APIs is an advantage.",
}

def check(status, importance="required", requirement="Python"):
    return RequirementCheck(
        requirement=requirement, importance=importance, status=status,
        evidence="" if status == "missing" else "Python (advanced)",
    )


ANALYSIS = MatchAnalysis(
    requirements=[
        check("met", requirement="Python"),
        check("met", requirement="SQL"),
        check("missing", requirement="Docker"),
        check("met", "advantage", requirement="REST APIs"),
    ],
    summary="Strong Python and SQL; no Docker.",
    what_to_emphasize=["Library Management API project"],
)


def fake_client(parsed_output=ANALYSIS, stop_reason="end_turn", error=None):
    """A client whose messages.parse returns a fixed answer (or raises)."""
    calls = []

    def parse(**request):
        calls.append(request)
        if error:
            raise error
        return SimpleNamespace(
            parsed_output=parsed_output,
            stop_reason=stop_reason,
            usage=Usage(input_tokens=900, output_tokens=150),
        )

    return SimpleNamespace(messages=SimpleNamespace(parse=parse), calls=calls)


def test_analyze_match_returns_the_analysis_and_counts_tokens(use_cv):
    use_cv(SAMPLE_CV)
    client = fake_client()
    ctx = ToolContext(client)

    outcome = execute_tool("analyze_match", JOB, ctx)

    assert not outcome.is_error
    report = json.loads(outcome.content)
    # Computed by the code: earned 2+2+0+1 = 5 of 7 possible -> 1 + 9 * 5/7 = 7.4 -> 7
    assert report["score"] == 7
    assert report["how_the_score_was_computed"].startswith("Required: 2 met, 0 partial, 1 missing.")
    assert len(report["requirements"]) == 4
    assert (ctx.input_tokens, ctx.output_tokens) == (900, 150)
    request = client.calls[0]
    assert request["output_format"] is MatchAnalysis
    # The CV comes from the file, and the job from Claude's input.
    assert "NOA EXAMPLE" in request["messages"][0]["content"]
    assert "Docker" in request["messages"][0]["content"]


def test_analyze_match_rejects_a_too_short_description(use_cv):
    use_cv(SAMPLE_CV)
    client = fake_client()
    outcome = execute_tool("analyze_match", {**JOB, "job_description": "Python dev"}, ToolContext(client))
    assert outcome.is_error
    assert client.calls == []  # no API call was made


def test_analyze_match_refusal_is_an_error_but_still_counted(use_cv):
    use_cv(SAMPLE_CV)
    ctx = ToolContext(fake_client(parsed_output=None, stop_reason="refusal"))
    outcome = execute_tool("analyze_match", JOB, ctx)
    assert outcome.is_error
    assert "stopped early" in outcome.content
    assert ctx.input_tokens == 900


def test_analyze_match_api_error_is_an_error_result(use_cv):
    use_cv(SAMPLE_CV)
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    outcome = execute_tool("analyze_match", JOB, ToolContext(fake_client(error=error)))
    assert outcome.is_error
    assert "analysis request failed" in outcome.content


@pytest.mark.parametrize(
    ("checks", "expected"),
    [
        ([check("met")], 10),  # everything met
        ([check("missing")], 1),  # nothing met
        ([check("partial")], 6),  # 1 + 9 * 0.5 = 5.5 -> rounded half up to 6
        # A required item counts double: missing it hurts more than missing an advantage.
        ([check("met", "advantage"), check("missing")], 4),  # 1 + 9 * 1/3 = 4
        ([check("met"), check("missing", "advantage")], 7),  # 1 + 9 * 2/3 = 7
    ],
)
def test_compute_score(checks, expected):
    assert compute_score(checks) == expected


def test_same_checks_always_give_the_same_score():
    assert len({compute_score(ANALYSIS.requirements) for _ in range(5)}) == 1


def test_analysis_needs_at_least_one_requirement():
    with pytest.raises(ValidationError):
        MatchAnalysis(requirements=[], summary="", what_to_emphasize=[])


def test_unknown_status_is_rejected():
    with pytest.raises(ValidationError):
        RequirementCheck(requirement="Python", importance="required", status="maybe", evidence="")


def test_analyze_match_invalid_answer_is_an_error_result(use_cv):
    use_cv(SAMPLE_CV)
    try:
        MatchAnalysis(requirements=[], summary="", what_to_emphasize=[])
    except ValidationError as validation_error:
        error = validation_error
    outcome = execute_tool("analyze_match", JOB, ToolContext(fake_client(error=error)))
    assert outcome.is_error
    assert "did not pass validation" in outcome.content


@pytest.mark.parametrize(
    "name",
    ["sample_cv.txt", "sample_cv_senior_backend.txt", "sample_cv_security_researcher.txt",
     "sample_cv_data_engineer.txt"],
)
def test_every_sample_cv_is_readable_and_fictional(use_cv, name):
    use_cv(config.PROJECT_ROOT / "sample_data" / name)
    text = read_cv()
    assert "EXPERIENCE" in text or "PROJECTS" in text
    assert "is a fictional person" in text  # never a real person's CV in the repository
