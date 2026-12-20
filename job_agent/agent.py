"""The agent loop: Claude asks for tools, the program runs them, repeat.

A hand-built agent loop on the raw Anthropic tool-use API (no agent framework).
One user request works like this:

    1. Send the conversation and the list of tools to Claude.
    2. If the response's stop_reason is "tool_use", Claude is asking for tools:
       run each one and send the results back. Each tool_result carries the id
       of the tool_use block it answers. Then go back to step 1.
    3. Any other stop_reason means Claude is done: return its answer.

Safety: the loop stops after MAX_TOOL_CALLS_PER_REQUEST tool calls, or once the
request costs MAX_COST_PER_REQUEST_USD. And Claude can only ask for the tools in
tools.TOOLS - there is no tool to apply for a job or send a message.
"""

import json
import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import anthropic
from anthropic.types import Message, MessageParam, ToolResultBlockParam

from job_agent import config
from job_agent.tools import TOOLS, ToolOutcome, execute_tool

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a job-search assistant for a computer science student in Israel.
Answer in the same language the user writes in (Hebrew or English).
Be concise and practical.

Tools:
- Use read_cv whenever you need facts about the user. Never invent skills,
  experience or other facts about the user. If the CV doesn't say it, say so.
- Before calling a tool, write one short sentence saying why you need it.
- You cannot search the web yet. Never invent job postings, companies or links.

You only suggest. You never apply for jobs or send messages for the user;
the user makes every decision."""


class AgentStop(StrEnum):
    """Why the agent stopped working on a request."""

    DONE = "done"  # Claude finished its answer
    TRUNCATED = "truncated"  # the answer was cut off at MAX_TOKENS
    MAX_TOOL_CALLS = "max_tool_calls"  # safety limit: too many tool calls
    COST_LIMIT = "cost_limit"  # safety limit: the request got too expensive
    REFUSAL = "refusal"  # Claude's safety system declined the request
    CUT_OFF_TOOL_CALL = "cut_off_tool_call"  # cut off at MAX_TOKENS in the middle of a tool request


class Limit(NamedTuple):
    """A safety limit that was reached."""

    stop: AgentStop
    reason: str  # e.g. "reached the limit of 10 tool calls per request"


# Stops after which the request is removed from the history (see run_agent).
_ROLLBACK_STOPS = {AgentStop.REFUSAL, AgentStop.CUT_OFF_TOOL_CALL}


@dataclass
class AgentResult:
    """The outcome of one user request, with its usage totals."""

    text: str = ""  # Claude's final answer (can be empty)
    stop: AgentStop = AgentStop.DONE
    notice: str = ""  # a message from the app to the user (limits, refusal...)
    api_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0  # None if the model's price is unknown


def run_agent(
    client: anthropic.Anthropic, messages: list[MessageParam], user_input: str
) -> AgentResult:
    """Answer one user request, running tools as needed.

    Adds the request, and every message that follows it, to `messages` (the
    conversation history). If the request fails - an API error, Ctrl+C, a
    refusal - all the messages it added are removed again, so the history stays
    valid for the next request. Like rolling back a database transaction.
    """
    start = len(messages)
    messages.append({"role": "user", "content": user_input})
    logger.debug("Request: %s", _short(user_input))  # log file only

    try:
        result = _agent_loop(client, messages)
    except BaseException:  # also KeyboardInterrupt (Ctrl+C)
        del messages[start:]
        raise

    if result.stop in _ROLLBACK_STOPS:
        del messages[start:]

    cost = "cost unknown" if result.cost_usd is None else f"~${result.cost_usd:.6f}"
    logger.info(
        "Finished (%s): %d API calls, %d tool calls, %d in / %d out tokens, %s",
        result.stop, result.api_calls, result.tool_calls,
        result.input_tokens, result.output_tokens, cost,
    )
    return result


def _agent_loop(client: anthropic.Anthropic, messages: list[MessageParam]) -> AgentResult:
    """The loop itself: call Claude, run the tools it asks for, repeat."""
    result = AgentResult()

    while True:
        response = _call_claude(client, messages)
        result.api_calls += 1
        result.input_tokens += response.usage.input_tokens
        result.output_tokens += response.usage.output_tokens
        result.cost_usd = estimate_cost(config.MODEL, result.input_tokens, result.output_tokens)
        _log_response(result.api_calls, response)

        tool_uses = [block for block in response.content if block.type == "tool_use"]

        if response.stop_reason == "refusal":
            result.stop = AgentStop.REFUSAL
            result.notice = (
                "Claude declined this request. It was removed from the conversation, "
                "so you can rephrase it and continue."
            )
            return result

        if response.stop_reason == "max_tokens" and tool_uses:
            # The tool request itself may be incomplete, so it must not be run,
            # and it must not stay in the history.
            result.stop = AgentStop.CUT_OFF_TOOL_CALL
            result.notice = (
                "Claude's tool request was cut off at MAX_TOKENS. The request was removed "
                "from the conversation. Try again, or raise MAX_TOKENS in config.py."
            )
            return result

        # Keep the FULL content, not only the text: thinking blocks must be sent
        # back unchanged, and the tool_use blocks are what the tool_results answer.
        # (An empty content list is not allowed in the history, hence the fallback.)
        messages.append(
            {"role": "assistant", "content": response.content or "(empty response)"}
        )

        if response.stop_reason != "tool_use":
            # end_turn: Claude is done. (pause_turn only happens with server
            # tools such as web search, which the agent does not use yet.)
            result.text = get_text(response)
            if response.stop_reason in ("max_tokens", "model_context_window_exceeded"):
                result.stop = AgentStop.TRUNCATED
                result.notice = "The answer was cut off at MAX_TOKENS."
            return result

        # Claude asked for tools. Check the safety limits BEFORE running anything.
        limit = _check_limits(result, requested=len(tool_uses))

        tool_results: list[ToolResultBlockParam] = []
        for block in tool_uses:
            if limit:
                outcome = ToolOutcome(f"Not run: the app {limit.reason}.", is_error=True)
            else:
                result.tool_calls += 1
                logger.info(
                    "Tool call %d/%d: %s %s", result.tool_calls,
                    config.MAX_TOOL_CALLS_PER_REQUEST, block.name,
                    json.dumps(block.input, ensure_ascii=False),
                )
                outcome = execute_tool(block.name, block.input)
                status = "ERROR" if outcome.is_error else "ok"
                logger.info(
                    "Result (%s, %s chars): %s", status, f"{len(outcome.content):,}",
                    _short(outcome.content),
                )
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,  # must match the tool_use it answers
                    "content": outcome.content,
                    "is_error": outcome.is_error,
                }
            )

        # Every tool_use must be answered in the very next message, and all the
        # answers go in ONE user message that holds only tool_result blocks.
        messages.append({"role": "user", "content": tool_results})

        if limit:
            # Close the turn with a short note, so the history ends with an
            # assistant message and Claude later knows why the work stopped.
            messages.append(
                {"role": "assistant", "content": f"[The app stopped: it {limit.reason}.]"}
            )
            result.stop = limit.stop
            result.notice = f"Stopped: the agent {limit.reason}. Write 'continue' to let it go on."
            logger.warning("Limit reached: %s", limit.reason)
            return result


def _call_claude(client: anthropic.Anthropic, messages: list[MessageParam]) -> Message:
    """Send the whole conversation and the tool list to Claude."""
    return client.messages.create(
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
        system=SYSTEM_PROMPT,
        tools=TOOLS,
        messages=messages,
        thinking={"type": "adaptive", "display": config.THINKING_DISPLAY},
        output_config={"effort": config.EFFORT},
    )


def _check_limits(result: AgentResult, requested: int) -> Limit | None:
    """Return the Limit that running `requested` more tools would break, if any."""
    max_calls = config.MAX_TOOL_CALLS_PER_REQUEST
    if result.tool_calls + requested > max_calls:
        return Limit(AgentStop.MAX_TOOL_CALLS, f"reached the limit of {max_calls} tool calls per request")
    max_cost = config.MAX_COST_PER_REQUEST_USD
    if result.cost_usd is not None and result.cost_usd >= max_cost:
        return Limit(AgentStop.COST_LIMIT, f"reached the cost limit of ${max_cost} per request")
    return None


def get_text(response: Message) -> str:
    """Join the text blocks of a response (skipping thinking and tool_use blocks)."""
    return "\n".join(block.text for block in response.content if block.type == "text")


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimate the cost in USD, or return None if the model's price is unknown."""
    prices = config.PRICES_PER_MILLION_TOKENS.get(model)
    if prices is None:
        return None
    input_price, output_price = prices
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


# --- Logging helpers --------------------------------------------------------


def _log_response(number: int, response: Message) -> None:
    """Log what Claude did in one response: its thinking, words and stop reason."""
    usage = response.usage
    logger.info(
        "API call %d: stop_reason=%s, tokens %d in / %d out",
        number, response.stop_reason, usage.input_tokens, usage.output_tokens,
    )
    for block in response.content:
        if block.type == "thinking" and block.thinking:
            logger.info("Thinks: %s", _short(block.thinking))
        elif block.type == "text" and response.stop_reason == "tool_use":
            logger.info("Says: %s", _short(block.text))  # usually why it needs the tool
        elif block.type == "text":
            logger.debug("Answer: %s", _short(block.text, 500))  # log file only


def _short(text: str, limit: int = 150) -> str:
    """One line, at most `limit` characters - for readable log lines."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
