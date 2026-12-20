"""Tests for the agent loop, with a fake Claude: no API calls, no cost.

FakeClient replays a scripted list of responses and records every request,
so each test can check exactly what the loop sent and how it reacted.
"""

import pytest
from anthropic.types import Message, TextBlock, ThinkingBlock, ToolUseBlock, Usage

from job_agent import config
from job_agent.agent import SYSTEM_PROMPT, AgentStop, run_agent
from job_agent.tools import TOOLS

SAMPLE_CV = config.PROJECT_ROOT / "sample_data" / "sample_cv.pdf"


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **request):
        # Save a copy of the history: the loop keeps adding to the same list.
        self.requests.append({**request, "messages": list(request["messages"])})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, *responses):
        self.messages = FakeMessages(responses)


def response(*blocks, stop_reason, input_tokens=100, output_tokens=20):
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model=config.MODEL,
        content=list(blocks),
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def text(value):
    return TextBlock(type="text", text=value)


def tool_use(block_id, name="read_cv", tool_input=None):
    return ToolUseBlock(type="tool_use", id=block_id, name=name, input=tool_input or {})


def assert_valid_history(messages):
    """The rules the real API enforces on the conversation history."""
    roles = [message["role"] for message in messages]
    assert roles[0] == "user"
    assert all(a != b for a, b in zip(roles, roles[1:])), f"roles must alternate: {roles}"
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or isinstance(message["content"], str):
            continue
        ids = [block.id for block in message["content"] if block.type == "tool_use"]
        if ids:
            answers = messages[index + 1]["content"]
            assert all(block["type"] == "tool_result" for block in answers)
            assert [block["tool_use_id"] for block in answers] == ids


@pytest.fixture(autouse=True)
def sample_cv(monkeypatch):
    monkeypatch.setattr(config, "CV_PATH", SAMPLE_CV)


def test_plain_answer_without_tools():
    client = FakeClient(response(text("Hi!"), stop_reason="end_turn"))
    messages = []

    result = run_agent(client, messages, "Hello")

    assert result.text == "Hi!"
    assert result.stop == AgentStop.DONE
    assert (result.api_calls, result.tool_calls) == (1, 0)
    assert [m["role"] for m in messages] == ["user", "assistant"]


def test_request_sends_tools_system_prompt_and_settings():
    client = FakeClient(response(text("Hi!"), stop_reason="end_turn"))
    run_agent(client, [], "Hello")

    request = client.messages.requests[0]
    assert request["model"] == config.MODEL
    assert request["tools"] == TOOLS
    assert request["system"] == SYSTEM_PROMPT
    assert request["thinking"] == {"type": "adaptive", "display": config.THINKING_DISPLAY}


def test_runs_a_tool_and_sends_the_result_back():
    client = FakeClient(
        response(text("Let me read your CV."), tool_use("toolu_1"), stop_reason="tool_use"),
        response(text("You know Python."), stop_reason="end_turn"),
    )
    messages = []

    result = run_agent(client, messages, "What are my skills?")

    # The second request ends with the tool result, answering the same id.
    tool_result = client.messages.requests[1]["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "toolu_1"
    assert tool_result["is_error"] is False
    assert "NOA EXAMPLE" in tool_result["content"]

    assert result.text == "You know Python."
    assert (result.api_calls, result.tool_calls) == (2, 1)
    assert (result.input_tokens, result.output_tokens) == (200, 40)  # summed over both calls
    assert len(messages) == 4
    assert_valid_history(messages)


def test_parallel_tool_calls_are_answered_in_one_message():
    client = FakeClient(
        response(tool_use("toolu_a"), tool_use("toolu_b"), stop_reason="tool_use"),
        response(text("Done."), stop_reason="end_turn"),
    )
    messages = []

    result = run_agent(client, messages, "Read my CV twice")

    answers = messages[2]["content"]
    assert [a["tool_use_id"] for a in answers] == ["toolu_a", "toolu_b"]
    assert result.tool_calls == 2
    assert_valid_history(messages)


def test_full_content_is_kept_including_thinking():
    thinking = ThinkingBlock(type="thinking", thinking="User wants skills.", signature="sig")
    client = FakeClient(
        response(thinking, tool_use("toolu_1"), stop_reason="tool_use"),
        response(text("Done."), stop_reason="end_turn"),
    )
    messages = []

    run_agent(client, messages, "Skills?")

    assert messages[1]["content"][0] is thinking  # sent back unchanged


def test_tool_error_is_sent_to_claude_and_the_loop_goes_on(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CV_PATH", tmp_path / "missing.pdf")
    client = FakeClient(
        response(tool_use("toolu_1"), stop_reason="tool_use"),
        response(text("I couldn't find your CV."), stop_reason="end_turn"),
    )
    messages = []

    result = run_agent(client, messages, "Skills?")

    tool_result = messages[2]["content"][0]
    assert tool_result["is_error"] is True
    assert "not found" in tool_result["content"]
    assert result.stop == AgentStop.DONE


def test_stops_at_the_tool_call_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_TOOL_CALLS_PER_REQUEST", 2)
    client = FakeClient(
        response(tool_use("toolu_1"), stop_reason="tool_use"),
        response(tool_use("toolu_2"), stop_reason="tool_use"),
        response(tool_use("toolu_3"), stop_reason="tool_use"),
    )
    messages = []

    result = run_agent(client, messages, "Loop forever")

    assert result.stop == AgentStop.MAX_TOOL_CALLS
    assert result.tool_calls == 2
    assert result.api_calls == 3
    assert "limit of 2 tool calls" in result.notice
    # The third tool was not run, but still got an (error) answer, and the
    # history ends with an assistant note, so it stays valid.
    assert messages[-2]["content"][0]["content"].startswith("Not run")
    assert messages[-1]["role"] == "assistant"
    assert_valid_history(messages)


def test_stops_at_the_cost_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_COST_PER_REQUEST_USD", 0.00001)
    client = FakeClient(response(tool_use("toolu_1"), stop_reason="tool_use"))
    messages = []

    result = run_agent(client, messages, "Expensive question")

    assert result.stop == AgentStop.COST_LIMIT
    assert result.tool_calls == 0  # nothing was run after the limit
    assert_valid_history(messages)


def test_refusal_removes_the_request_from_the_history():
    earlier = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    messages = list(earlier)
    client = FakeClient(response(stop_reason="refusal"))

    result = run_agent(client, messages, "Something refused")

    assert result.stop == AgentStop.REFUSAL
    assert messages == earlier


def test_tool_request_cut_off_at_max_tokens_is_removed():
    client = FakeClient(response(text("Let me"), tool_use("toolu_1"), stop_reason="max_tokens"))
    messages = []

    result = run_agent(client, messages, "Skills?")

    assert result.stop == AgentStop.CUT_OFF_TOOL_CALL
    assert result.tool_calls == 0
    assert messages == []


def test_truncated_answer_is_kept_with_a_note():
    client = FakeClient(response(text("A long answer that"), stop_reason="max_tokens"))
    messages = []

    result = run_agent(client, messages, "Tell me everything")

    assert result.stop == AgentStop.TRUNCATED
    assert result.text == "A long answer that"
    assert len(messages) == 2


def test_api_error_mid_loop_rolls_back_the_whole_request():
    earlier = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    messages = list(earlier)
    client = FakeClient(
        response(tool_use("toolu_1"), stop_reason="tool_use"),
        ConnectionError("network down"),
    )

    with pytest.raises(ConnectionError):
        run_agent(client, messages, "Skills?")

    assert messages == earlier
