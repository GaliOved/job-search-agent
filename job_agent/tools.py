"""The agent's tools: the functions Claude may ask the program to run.

Claude never runs anything itself. It can only *ask* for a tool by name (a
`tool_use` block in its response). The agent loop then calls `execute_tool`,
which runs the matching Python function and returns the result as text.

To add a tool: write the function, describe it in TOOLS (what Claude sees),
and register it in TOOL_FUNCTIONS (what the program actually runs).
"""

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from anthropic.types import ToolParam
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from job_agent import config

logger = logging.getLogger(__name__)


class ToolError(Exception):
    """An expected tool failure (missing file, bad input...).

    Its message is sent to Claude, so it should say what went wrong and how to fix it.
    """


@dataclass
class ToolOutcome:
    """What one tool run produced: the text for Claude, and whether it is an error."""

    content: str
    is_error: bool = False


def display_path(path: Path) -> str:
    """Show a path relative to the project folder.

    Tool messages are sent to the API, so they should not reveal the user's
    home folder (and user name) when a short relative path is enough.
    """
    try:
        return str(path.relative_to(config.PROJECT_ROOT))
    except ValueError:
        return path.name


# --- Tools ----------------------------------------------------------------


def read_cv() -> str:
    """Return the text of the user's CV.

    The file comes from config.CV_PATH, never from Claude. If Claude could pass
    a path, a prompt injection (for example, hidden text in a job posting) could
    make the agent read any file on the computer.

    Supports PDF files (text extracted with pypdf) and plain text (.txt, .md).
    Raises ToolError if the file is missing, unsupported, unreadable or empty.
    """
    path = config.CV_PATH
    shown = display_path(path)
    if not path.is_file():
        raise ToolError(f"CV file not found at {shown}. Set CV_PATH in .env to your CV file.")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = _read_pdf_text(path)
    elif suffix in (".txt", ".md"):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ToolError(f"{shown} is not a UTF-8 text file.") from error
    else:
        raise ToolError(f"Unsupported CV file type '{suffix}'. Use a .pdf, .txt or .md file.")

    text = text.strip()
    if not text:
        raise ToolError(
            f"No text found in {shown}. If it is a scanned PDF (a picture of text), "
            "export the CV again as a text-based PDF."
        )
    return text


def _read_pdf_text(path: Path) -> str:
    """Extract the text of every page of a PDF."""
    try:
        reader = PdfReader(path)
        # extract_text() can return an empty string for a page with no text layer.
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except PdfReadError as error:  # broken, truncated or password-protected PDF
        raise ToolError(f"Could not read the PDF {display_path(path)}: {error}") from error


# --- What Claude sees ------------------------------------------------------

# Each tool is described by a name, a description (Claude reads it to decide
# WHEN to use the tool, so it matters as much as a prompt) and a JSON Schema
# of its input. read_cv takes no input, so its schema has no properties.
TOOLS: list[ToolParam] = [
    {
        "name": "read_cv",
        "description": (
            "Read the user's CV (resume) and return it as plain text. "
            "Use it whenever you need facts about the user: skills, education, "
            "projects, work experience or languages. Never guess these facts - "
            "read the CV. Takes no input: the app decides which file to read."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]

# --- What the program runs -------------------------------------------------

# Tool name (as Claude asks for it) -> the Python function that runs it.
TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "read_cv": read_cv,
}


def execute_tool(name: str, tool_input: object) -> ToolOutcome:
    """Run the tool Claude asked for and return its result.

    Never raises: every failure becomes an error result (is_error=True) that is
    sent back to Claude, so Claude can explain the problem or try something
    else, instead of the whole chat crashing.
    """
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        available = ", ".join(TOOL_FUNCTIONS)
        return ToolOutcome(f"Error: unknown tool '{name}'. Available tools: {available}.", True)
    if not isinstance(tool_input, dict):
        return ToolOutcome(f"Error: the input for {name} must be a JSON object.", True)

    # Check the input against the function's parameters BEFORE calling it, so
    # bad input from Claude (a missing or unexpected argument) gets a clear message.
    try:
        inspect.signature(function).bind(**tool_input)
    except TypeError as error:
        return ToolOutcome(f"Error: invalid input for {name}: {error}", True)

    try:
        result = function(**tool_input)
    except ToolError as error:
        return ToolOutcome(f"Error: {error}", True)
    except Exception:
        # A bug in our own code. Keep the chat alive, and keep the full
        # traceback in the log file for debugging.
        logger.exception("Tool %s crashed", name)
        return ToolOutcome(f"Error: the {name} tool failed unexpectedly (details in the app log).", True)

    limit = config.MAX_TOOL_RESULT_CHARS
    if len(result) > limit:
        result = result[:limit] + f"\n[... cut: the result was longer than {limit:,} characters]"
    return ToolOutcome(result)
