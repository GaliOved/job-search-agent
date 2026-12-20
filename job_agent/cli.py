"""CLI chat with the job-search agent.

Run from the project root:
    python -m job_agent.cli

The Claude API is stateless: it does not remember earlier requests.
So this program keeps the whole conversation in a list (`messages`) and sends
all of it with every request. The agent loop (agent.py) adds Claude's tool
calls and their results to the same list.
"""

import argparse
from collections.abc import Callable

import anthropic
from anthropic.types import MessageParam

from job_agent import config, database, demo
from job_agent.agent import AgentResult, run_agent
from job_agent.logs import setup_logging
from job_agent.tools import display_path

PASTE_END = "/end"

HELP_TEXT = (
    "Commands: /paste - send a text with several lines (a job description), "
    "/jobs [status] - show your saved jobs (no API call), "
    "/reset - start a new conversation, /stats - show usage so far, "
    "/help - show this, /exit - quit"
)

DEMO_TEXT = (
    "Demo mode: a recorded conversation is replayed, with the fake CV in sample_data/. "
    "The agent loop, the tools and a temporary database run for real; Claude's answers "
    "and the job boards come from the recording. No API key, nothing is spent.\n"
    "Press Enter to ask each recorded question. Commands like /jobs work too; "
    "/reset starts the demo again."
)


def read_paste(read_line: Callable[[], str] | None = None) -> str:
    """Read a pasted text with several lines, up to a line that says /end.

    input() reads only one line, so without this, a pasted job description
    would arrive as many separate requests - one per line.
    read_line defaults to input(), looked up at call time (not when Python
    reads this file), so the tests can replace it.
    """
    read_line = read_line or input
    print(f"Paste the text. Your question can be the first line. Then type {PASTE_END} on its own line.")
    lines = []
    while (line := read_line()).strip() != PASTE_END:
        lines.append(line)
    return "\n".join(lines).strip()


def show_jobs(command: str) -> str:
    """/jobs or /jobs <status>: the saved jobs, read from the database (no API call, free)."""
    parts = command.split()
    status = parts[1] if len(parts) > 1 else None
    if status is not None and status not in database.STATUSES:
        return f"Unknown status '{status}'. Use one of: {', '.join(database.STATUSES)}."
    try:
        return database.describe_jobs(status)
    except database.TrackerError as error:
        return f"[error] {error}"


def describe_api_error(error: anthropic.APIError) -> str:
    """Turn an API exception into a short, friendly message.

    The checks go from the most specific error class to the most general one.
    """
    if isinstance(error, anthropic.AuthenticationError):
        return "The API key was rejected. Check ANTHROPIC_API_KEY in .env."
    if isinstance(error, anthropic.PermissionDeniedError):
        return "This API key is not allowed to do that."
    if isinstance(error, anthropic.NotFoundError):
        return f"Model '{config.MODEL}' was not found. Check ANTHROPIC_MODEL in .env."
    if isinstance(error, anthropic.RateLimitError):
        return "Too many requests (still failing after automatic retries). Wait a minute and try again."
    if isinstance(error, anthropic.BadRequestError):
        if "credit balance" in error.message.lower():
            return "Your API credit is used up. Check Billing in the Claude Console."
        return f"The request was rejected: {error.message}"
    if isinstance(error, anthropic.APIStatusError):
        return f"API error {error.status_code}: {error.message}"
    if isinstance(error, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check your internet connection."
    return f"Unexpected API error: {error}"


def print_result(result: AgentResult) -> None:
    """Print Claude's answer, its sources and any note from the app."""
    if result.text or not result.notice:
        print(f"\nClaude: {result.text or '(no text in the answer)'}")
    if result.sources:
        print("\nSources:")
        for number, (title, url) in enumerate(result.sources, start=1):
            print(f"  {number}. {title} - {url}")
    if result.notice:
        print(f"[note] {result.notice}")


def usage_line(result: AgentResult, cost_text: str) -> str:
    """One line with what this request used."""
    parts = [f"{result.api_calls} API calls", f"{result.tool_calls} tool calls"]
    if result.web_searches:
        parts.append(f"{result.web_searches} web searches")
    if result.web_fetches:
        parts.append(f"{result.web_fetches} pages fetched")
    tokens = (
        f"tokens: {result.total_input_tokens} in ({result.cache_read_tokens} from cache) "
        f"/ {result.output_tokens} out"
    )
    return f"[{', '.join(parts)} | {tokens} | {cost_text}]"


def run_chat(demo_mode: bool = False) -> None:
    """Run the chat loop until the user types /exit."""
    show = None  # the demo, in demo mode
    if demo_mode:
        try:
            show = demo.start()
        except demo.DemoError as error:
            print(f"[demo] {error}")
            raise SystemExit(1)
        client = show.client
    else:
        try:
            api_key = config.get_api_key()
        except config.ConfigError as error:
            print(f"[config error] {error}")
            raise SystemExit(1)
        # The SDK already retries temporary failures (rate limits, server errors)
        # a couple of times before it raises an exception.
        client = anthropic.Anthropic(api_key=api_key)
    setup_logging()
    messages: list[MessageParam] = []
    # Money spent since the program started. /reset clears the conversation,
    # not the spending, so this keeps counting across conversations.
    session_cost = 0.0

    print(f"Job search agent - model: {config.MODEL} | CV: {display_path(config.CV_PATH)}")
    print(f"Each agent step is shown below and logged to {display_path(config.LOG_PATH)}")
    print(HELP_TEXT)
    if show:
        print(DEMO_TEXT)

    while True:
        question = show.next_question() if show else None
        user_input = input(f"\nYou: {question}  (press Enter)" if question else "\nYou: ").strip()
        from_demo = bool(question) and not user_input
        if from_demo:
            user_input = show.take_question()

        if not user_input:
            continue
        if user_input == "/paste":
            user_input = read_paste()
            if not user_input:
                print("Nothing was pasted.")
                continue
        elif user_input == "/exit":
            break
        if user_input == "/help":
            print(HELP_TEXT)
            continue
        if user_input.split()[0] == "/jobs":
            print(show_jobs(user_input))
            continue
        if user_input == "/reset":
            messages = []
            if show:
                show.restart()
                client = show.client
                print("Started the demo again, with an empty database.")
            else:
                print("Started a new conversation. (The session cost keeps counting.)")
            continue
        if user_input == "/stats":
            print(
                f"Model: {config.MODEL} | messages in this conversation: {len(messages)} | "
                f"estimated cost this session: ~${session_cost:.6f}"
            )
            continue

        if show and not from_demo:
            if show.next_question():
                print("The demo answers only its recorded questions: press Enter to ask the next one.")
            else:
                print("The demo is over. Type /jobs to see the tracker, /reset to watch it again, or /exit.")
            continue

        try:
            result = run_agent(client, messages, user_input)
        except anthropic.APIError as error:
            # run_agent already removed this request from the history.
            print(f"[error] {describe_api_error(error)}")
            continue
        except demo.DemoError as error:
            print(f"[demo] {error}")
            continue

        print_result(result)

        if result.cost_usd is None:
            cost_text = "cost unknown for this model"
        elif show:
            cost_text = f"the recording cost ~${result.cost_usd:.6f}; this replay is free"
        else:
            session_cost += result.cost_usd
            # 6 decimals: one cheap-model answer can cost less than $0.0001.
            cost_text = f"~${result.cost_usd:.6f} (session total ~${session_cost:.6f})"
        print(usage_line(result, cost_text))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m job_agent.cli", description="Chat with the job search agent.")
    parser.add_argument(
        "--demo", action="store_true", help="replay a recorded conversation: no API key, no cost"
    )
    args = parser.parse_args(argv)
    try:
        run_chat(demo_mode=args.demo)
    except (KeyboardInterrupt, EOFError):
        # Ctrl+C or Ctrl+D: exit cleanly instead of showing a traceback.
        print()
    print("Bye!")


if __name__ == "__main__":
    main()
