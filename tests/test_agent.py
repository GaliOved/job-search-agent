"""Tests for the agent loop, with a fake Claude: no API calls, no cost.

FakeClient replays a scripted list of responses and records every request,
so each test can check exactly what the loop sent and how it reacted.
"""

from types import SimpleNamespace

import pytest
from anthropic.types import (
    CitationsWebSearchResultLocation,
    Message,
    ServerToolUsage,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
    WebSearchResultBlock,
    WebSearchToolResultBlock,
)

from job_agent import config
from job_agent.agent import AgentStop, estimate_cost, run_agent, system_prompt
from job_agent.matching import MatchAnalysis, RequirementCheck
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

    # analyze_match uses parse(); the same scripted list serves both.
    parse = create


class FakeClient:
    def __init__(self, *responses):
        self.messages = FakeMessages(responses)


def response(
    *blocks, stop_reason, input_tokens=100, output_tokens=20, web_searches=0,
    cache_write=None, cache_read=None,
):
    server_tool_use = None
    if web_searches:
        server_tool_use = ServerToolUsage(web_search_requests=web_searches, web_fetch_requests=0)
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model=config.MODEL,
        content=list(blocks),
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(
            input_tokens=input_tokens, output_tokens=output_tokens, server_tool_use=server_tool_use,
            cache_creation_input_tokens=cache_write, cache_read_input_tokens=cache_read,
        ),
    )


def text(value):
    return TextBlock(type="text", text=value)


def tool_use(block_id, name="read_cv", tool_input=None):
    return ToolUseBlock(type="tool_use", id=block_id, name=name, input=tool_input or {})


def web_search_call(block_id="srvtoolu_1", query="junior python developer israel"):
    return ServerToolUseBlock(type="server_tool_use", id=block_id, name="web_search", input={"query": query})


def web_search_result(tool_use_id="srvtoolu_1"):
    return WebSearchToolResultBlock(
        type="web_search_tool_result",
        tool_use_id=tool_use_id,
        content=[
            WebSearchResultBlock(
                type="web_search_result", url="https://jobs.example.com/1",
                title="Junior Python Developer", encrypted_content="enc", page_age=None,
            )
        ],
    )


def cited_text(value, url="https://jobs.example.com/1", title="Junior Python Developer"):
    citation = CitationsWebSearchResultLocation(
        type="web_search_result_location", url=url, title=title,
        cited_text="...", encrypted_index="idx",
    )
    return TextBlock(type="text", text=value, citations=[citation])


def assert_valid_history(messages):
    """The rules the real API enforces on the conversation history."""
    roles = [message["role"] for message in messages]
    assert roles[0] == "user"
    # Two assistant messages in a row are fine (a paused turn and its
    # continuation), but two user messages in a row are not.
    assert ("user", "user") not in zip(roles, roles[1:]), f"bad roles: {roles}"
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
    assert request["system"] == system_prompt()
    assert request["thinking"] == {"type": "adaptive", "display": config.THINKING_DISPLAY}
    assert request["cache_control"] == {"type": "ephemeral"}  # prompt caching is on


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


# --- Server tools: web search, pause_turn, sources, cost ---------------------


def test_web_search_answer_text_sources_and_cost():
    client = FakeClient(
        response(
            text("I'll search for junior jobs."), web_search_call(), web_search_result(),
            text("I found one: "), cited_text("Junior Python Developer at Example"), text("."),
            stop_reason="end_turn", input_tokens=5000, output_tokens=200, web_searches=1,
        )
    )
    messages = []

    result = run_agent(client, messages, "Find me jobs")

    # Only the text after the last tool block is the answer, joined without separators.
    assert result.text == "I found one: Junior Python Developer at Example."
    assert result.sources == [("Junior Python Developer", "https://jobs.example.com/1")]
    assert result.web_searches == 1
    assert result.cost_usd == pytest.approx(estimate_cost(config.MODEL, 5000, 200) + 0.01)
    assert result.tool_calls == 0  # server tools are not run by this program
    assert_valid_history(messages)


def test_pause_turn_is_continued():
    client = FakeClient(
        response(web_search_call(), web_search_result(), stop_reason="pause_turn", web_searches=1),
        response(text("Here are the jobs."), stop_reason="end_turn"),
    )
    messages = []

    result = run_agent(client, messages, "Find me jobs")

    assert result.text == "Here are the jobs."
    assert result.api_calls == 2
    # The continuation request ends with the paused content, unchanged.
    second_request = client.messages.requests[1]["messages"]
    assert second_request[-1]["role"] == "assistant"
    assert [m["role"] for m in messages] == ["user", "assistant", "assistant"]
    assert_valid_history(messages)


def test_too_many_pauses_stop_and_roll_back(monkeypatch):
    monkeypatch.setattr(config, "MAX_PAUSE_CONTINUATIONS", 1)
    client = FakeClient(
        response(web_search_call(), stop_reason="pause_turn"),
        response(web_search_call("srvtoolu_2"), stop_reason="pause_turn"),
    )
    messages = []

    result = run_agent(client, messages, "Find me jobs")

    assert result.stop == AgentStop.TOO_MANY_PAUSES
    assert result.rolled_back
    assert messages == []


def test_limit_with_a_waiting_server_tool_rolls_back(monkeypatch):
    monkeypatch.setattr(config, "MAX_TOOL_CALLS_PER_REQUEST", 0)
    # A server tool call with no result yet, next to a client tool call.
    client = FakeClient(response(web_search_call(), tool_use("toolu_1"), stop_reason="tool_use"))
    messages = []

    result = run_agent(client, messages, "Find jobs and read my CV")

    assert result.stop == AgentStop.MAX_TOOL_CALLS
    assert result.rolled_back
    assert messages == []


def test_analyze_match_cost_is_added_to_the_request():
    analysis = MatchAnalysis(
        requirements=[RequirementCheck(requirement="Python", importance="required",
                                       status="met", evidence="Python (advanced)")],
        summary="Good fit.", what_to_emphasize=["Projects"],
    )
    job = {
        "job_title": "Backend Developer", "company": "Example",
        "job_description": "Backend developer with Python and SQL for a growing team in Tel Aviv.",
    }
    client = FakeClient(
        response(tool_use("toolu_1", name="analyze_match", tool_input=job), stop_reason="tool_use"),
        # The tool's own API call (messages.parse):
        SimpleNamespace(parsed_output=analysis, stop_reason="end_turn",
                        usage=Usage(input_tokens=1000, output_tokens=300)),
        response(text("Score 7/10."), stop_reason="end_turn"),
    )

    result = run_agent(client, [], "Does this job fit me?")

    assert result.text == "Score 7/10."
    assert (result.input_tokens, result.output_tokens) == (1200, 340)  # 2 agent calls + 1 tool call
    assert result.tool_calls == 1


def test_system_prompt_includes_todays_date():
    from datetime import date

    assert "2026-12-20" in system_prompt(date(2026, 12, 20))


def test_cache_tokens_are_counted_at_their_own_prices():
    client = FakeClient(
        response(text("Hi!"), stop_reason="end_turn",
                 input_tokens=100, output_tokens=20, cache_write=1000, cache_read=5000)
    )

    result = run_agent(client, [], "Hello")

    assert (result.cache_write_tokens, result.cache_read_tokens) == (1000, 5000)
    assert result.total_input_tokens == 6100
    prices = config.PRICES_PER_MILLION_TOKENS[config.MODEL]
    expected = (100 * prices.input + 20 * prices.output
                + 1000 * prices.cache_write + 5000 * prices.cache_read) / 1_000_000
    assert result.cost_usd == pytest.approx(expected)
    # Reading from the cache is much cheaper than sending the same tokens again.
    assert prices.cache_read < prices.input / 5


def test_system_prompt_sets_the_hebrew_address_form(monkeypatch):
    assert "address the user in the feminine form" in system_prompt()
    monkeypatch.setattr(config, "HEBREW_ADDRESS_FORM", "masculine")
    assert "address the user in the masculine form" in system_prompt()


def test_system_prompt_says_not_to_narrow_by_languages_or_tools():
    assert "Never narrow by languages or" in system_prompt()


def test_system_prompt_rules_found_in_real_runs():
    prompt = system_prompt()
    assert "never leave out or\n  warn about a position for its age" in prompt
    assert 'marked "not checked"' in prompt
    assert "scan that level with no title_words, and do not read the CV" in prompt


def test_system_prompt_tracker_rules():
    prompt = system_prompt()
    assert "never assume they applied" in prompt
    assert "only a title and a company" in prompt
    assert "don't pass the description: the\n  program reads it" in prompt


def test_system_prompt_tells_the_agent_where_search_looks(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_ALLOWED_DOMAINS", ["comeet.com", "greenhouse.io"])
    assert "only covers these job-board sites: comeet.com, greenhouse.io" in system_prompt()
    monkeypatch.setattr(config, "WEB_SEARCH_ALLOWED_DOMAINS", None)
    assert "only covers" not in system_prompt()
