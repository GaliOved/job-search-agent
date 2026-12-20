"""Tests for the CLI chat. No API calls: the agent loop is replaced by a fake."""

import logging

import anthropic
import httpx2
import pytest

from job_agent import cli, config, database
from job_agent.agent import AgentResult
from job_agent.cli import read_paste, show_jobs
from job_agent.logs import setup_logging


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


# --- The chat loop -------------------------------------------------------------------------


@pytest.fixture
def chat(monkeypatch):
    """Run the chat with typed lines and a fake agent. Returns what the fake agent was asked."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-never-sent")
    asked = []

    def run(*lines, agent_result=None, error=None):
        typed = iter(lines)
        monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))

        def fake_agent(client, messages, user_input):
            asked.append(user_input)
            if error:
                raise error
            messages.append({"role": "user", "content": user_input})
            return agent_result or AgentResult(text="Found 2 jobs.", api_calls=1, cost_usd=0.0005)

        monkeypatch.setattr(cli, "run_agent", fake_agent)
        cli.main([])
        return asked

    return run


def test_a_question_goes_to_the_agent_and_its_answer_and_cost_are_shown(chat, capsys):
    asked = chat("Find junior jobs", "/exit")

    output = capsys.readouterr().out
    assert asked == ["Find junior jobs"]
    assert "Claude: Found 2 jobs." in output
    assert "~$0.000500 (session total ~$0.000500)" in output
    assert output.rstrip().endswith("Bye!")


def test_commands_never_call_the_agent(chat, capsys):
    database.save_job("Backend Developer", "Example", status="applied")

    asked = chat("", "/help", "/jobs applied", "/stats", "/reset", "/exit")

    output = capsys.readouterr().out
    assert asked == []
    assert "Backend Developer" in output
    assert "messages in this conversation: 0" in output
    assert "Started a new conversation" in output


def test_reset_clears_the_conversation_but_not_the_cost(chat, capsys):
    chat("first", "/stats", "/reset", "/stats", "/exit")

    stats = [line for line in capsys.readouterr().out.splitlines() if "messages in this conversation" in line]
    assert "messages in this conversation: 1" in stats[0]
    assert "messages in this conversation: 0" in stats[1]
    assert "~$0.000500" in stats[1]  # the cost keeps counting


def test_a_pasted_text_is_sent_as_one_request(chat):
    asked = chat("/paste", "How well does this fit?", "Requirements: Python", "/end", "/exit")
    assert asked == ["How well does this fit?\nRequirements: Python"]


def test_an_empty_paste_is_not_sent(chat, capsys):
    asked = chat("/paste", "/end", "/exit")
    assert asked == []
    assert "Nothing was pasted." in capsys.readouterr().out


def test_an_api_error_is_shown_and_the_chat_goes_on(chat, capsys):
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    asked = chat("first", "second", "/exit", error=error)

    assert asked == ["first", "second"]
    assert capsys.readouterr().out.count("Could not reach the Claude API") == 2


def test_sources_notices_and_unknown_costs_are_shown(chat, capsys):
    result = AgentResult(
        text="",
        notice="Stopped: the limit of 10 tool calls was reached.",
        sources=[("Careers", "https://example.com/jobs")],
        web_searches=2,
        web_fetches=1,
        cost_usd=None,
    )
    chat("Find jobs", "/exit", agent_result=result)

    output = capsys.readouterr().out
    assert "Claude:" not in output  # no empty answer line when there is a notice
    assert "1. Careers - https://example.com/jobs" in output
    assert "[note] Stopped: the limit of 10 tool calls was reached." in output
    assert "2 web searches, 1 pages fetched" in output
    assert "cost unknown for this model" in output


def test_ctrl_c_and_ctrl_d_quit_cleanly(chat, capsys, monkeypatch):
    for quit_key in (KeyboardInterrupt, EOFError):
        def press(prompt="", quit_key=quit_key):
            raise quit_key

        monkeypatch.setattr("builtins.input", press)
        cli.main([])
        assert capsys.readouterr().out.rstrip().endswith("Bye!")


def test_without_an_api_key_the_chat_does_not_start(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(SystemExit):
        cli.run_chat()
    assert "[config error]" in capsys.readouterr().out


@pytest.mark.parametrize("error, expected", [
    (anthropic.AuthenticationError, "API key was rejected"),
    (anthropic.PermissionDeniedError, "not allowed"),
    (anthropic.NotFoundError, "was not found"),
    (anthropic.RateLimitError, "Too many requests"),
    (anthropic.InternalServerError, "API error 500"),
])
def test_api_errors_get_friendly_messages(error, expected):
    status = {
        anthropic.AuthenticationError: 401, anthropic.PermissionDeniedError: 403,
        anthropic.NotFoundError: 404, anthropic.RateLimitError: 429, anthropic.InternalServerError: 500,
    }[error]
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request)
    assert expected in cli.describe_api_error(error("failed", response=response, body=None))


def test_a_used_up_credit_gets_its_own_message():
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(400, request=request)
    error = anthropic.BadRequestError("Your credit balance is too low", response=response, body=None)
    assert "credit is used up" in cli.describe_api_error(error)


# --- Logging -----------------------------------------------------------------------------


def test_logging_goes_to_the_private_log_file_and_the_console(capsys):
    setup_logging()
    setup_logging()  # a second call adds nothing

    logger = logging.getLogger("job_agent")
    assert len(logger.handlers) == 2
    logging.getLogger("job_agent.agent").info("Tool call 1/10: read_cv {}")
    logging.getLogger("job_agent.agent").debug("detail for the file only")

    assert "  [agent] Tool call 1/10: read_cv {}" in capsys.readouterr().err
    log_text = config.LOG_PATH.read_text(encoding="utf-8")
    assert "Tool call 1/10: read_cv {}" in log_text
    assert "detail for the file only" in log_text
