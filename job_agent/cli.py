"""Basic CLI chat with Claude (stage 2: plain chat, no tools yet).

Run from the project root:
    python -m job_agent.cli

The Claude API is stateless: it does not remember earlier requests.
So this program keeps the whole conversation in a list (`messages`)
and sends all of it with every new question.
"""

import anthropic
from anthropic.types import Message, MessageParam

from job_agent import config

SYSTEM_PROMPT = """\
You are a helpful job-search assistant for a computer science student in Israel.
Answer in the same language the user writes in (Hebrew or English).
Be concise and practical.
You cannot search the web or read files yet. Never invent job postings,
companies, links, or facts about the user. If you don't know, say so."""

HELP_TEXT = (
    "Commands: /reset - start a new conversation, /stats - show usage so far, "
    "/help - show this, /exit - quit"
)


def ask_claude(client: anthropic.Anthropic, messages: list[MessageParam]) -> Message:
    """Send the whole conversation to Claude and return its response."""
    return client.messages.create(
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
        output_config={"effort": config.EFFORT},
    )


def get_text(response: Message) -> str:
    """Join the text blocks of a response (skipping thinking blocks)."""
    return "\n".join(block.text for block in response.content if block.type == "text")


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimate the cost in USD, or return None if the model's price is unknown."""
    prices = config.PRICES_PER_MILLION_TOKENS.get(model)
    if prices is None:
        return None
    input_price, output_price = prices
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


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


def run_chat() -> None:
    """Run the chat loop until the user types /exit."""
    try:
        api_key = config.get_api_key()
    except config.ConfigError as error:
        print(f"[config error] {error}")
        raise SystemExit(1)

    # The SDK already retries temporary failures (rate limits, server errors)
    # a couple of times before it raises an exception.
    client = anthropic.Anthropic(api_key=api_key)
    messages: list[MessageParam] = []
    # Money spent since the program started. /reset clears the conversation,
    # not the spending, so this keeps counting across conversations.
    session_cost = 0.0

    print(f"Job search chat - model: {config.MODEL}")
    print(HELP_TEXT)

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue
        if user_input == "/exit":
            break
        if user_input == "/help":
            print(HELP_TEXT)
            continue
        if user_input == "/reset":
            messages = []
            print("Started a new conversation. (The session cost keeps counting.)")
            continue
        if user_input == "/stats":
            print(
                f"Model: {config.MODEL} | messages in this conversation: {len(messages)} | "
                f"estimated cost this session: ~${session_cost:.6f}"
            )
            continue

        messages.append({"role": "user", "content": user_input})

        try:
            response = ask_claude(client, messages)
        except anthropic.APIError as error:
            # The question never got an answer, so remove it from the history.
            messages.pop()
            print(f"[error] {describe_api_error(error)}")
            continue

        # Keep the full content, not only the text: the model's thinking blocks
        # must be sent back unchanged, and in stage 3 the tool calls live here too.
        messages.append({"role": "assistant", "content": response.content})

        print(f"\nClaude: {get_text(response) or '(no text in the answer)'}")

        if response.stop_reason == "max_tokens":
            print("[note] The answer was cut off at MAX_TOKENS.")
        elif response.stop_reason == "refusal":
            print("[note] Claude declined to answer this request.")

        usage = response.usage
        cost = estimate_cost(config.MODEL, usage.input_tokens, usage.output_tokens)
        if cost is None:
            cost_text = "cost unknown for this model"
        else:
            session_cost += cost
            # 6 decimals: one cheap-model answer can cost less than $0.0001.
            cost_text = f"~${cost:.6f} (session total ~${session_cost:.6f})"
        print(f"[tokens: {usage.input_tokens} in / {usage.output_tokens} out | {cost_text}]")


def main() -> None:
    try:
        run_chat()
    except (KeyboardInterrupt, EOFError):
        # Ctrl+C or Ctrl+D: exit cleanly instead of showing a traceback.
        print()
    print("Bye!")


if __name__ == "__main__":
    main()
