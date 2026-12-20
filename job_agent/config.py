"""Central configuration: every setting the app needs, in one place.

Values come from environment variables (loaded from .env) with safe defaults.
To change the model or a limit, change it here or in .env - never anywhere else.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from the project root. Variables that are already set in the real
# environment win over the values in .env (load_dotenv does not override them).
load_dotenv(PROJECT_ROOT / ".env")


class ConfigError(Exception):
    """A required setting is missing or invalid."""


# --- Model ---------------------------------------------------------------

# The cheapest suitable model for development. For real use, switch to a
# stronger model by setting ANTHROPIC_MODEL in .env (no code change needed).
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

# Upper limit for the length of one answer, in tokens.
MAX_TOKENS = 2048

# How much the model thinks before answering: low | medium | high | xhigh | max.
# Thinking tokens are billed as output tokens, so "low" keeps a simple chat cheap.
EFFORT = "low"

# "summarized" returns a short, readable summary of the model's thinking, so the
# log can show how the agent "thinks". It costs the same as hiding it ("omitted").
THINKING_DISPLAY = "summarized"

# --- Agent limits (safety and cost) ---------------------------------------

# One user request may run at most this many tools. Stops endless tool loops.
MAX_TOOL_CALLS_PER_REQUEST = 10

# One user request stops once its estimated cost reaches this many USD.
# Checked between API calls, so the last call can go slightly past it.
MAX_COST_PER_REQUEST_USD = 0.05

# Tool results longer than this are cut, so one huge file or web page cannot
# fill the context (and the bill). 20,000 characters is about 5,000 tokens.
MAX_TOOL_RESULT_CHARS = 20_000

# --- Cost estimates ------------------------------------------------------

# USD per 1 million tokens: (input, output). Used only to show cost estimates;
# the real bill is in the Claude Console. Prices as of Dec 2026 - see
# https://platform.claude.com/docs/en/about-claude/pricing
PRICES_PER_MILLION_TOKENS = {
    "claude-haiku-5-5": (0.10, 0.50),  # for prompts up to 100K tokens
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

# --- Paths ---------------------------------------------------------------

# Relative paths are resolved from the project root.
# For tests and demos, set CV_PATH=sample_data/sample_cv.pdf (a fake CV).
CV_PATH = PROJECT_ROOT / os.getenv("CV_PATH", "private/my_cv.pdf")

# Each agent step is logged here. private/ is ignored by git.
LOG_PATH = PROJECT_ROOT / "private" / "agent.log"


def get_api_key() -> str:
    """Return the Anthropic API key, or raise ConfigError if it is missing."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "ANTHROPIC_API_KEY is not set.\n"
            "Copy .env.example to .env and put your API key in it."
        )
    return api_key
