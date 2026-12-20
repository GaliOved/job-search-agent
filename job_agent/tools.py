"""The agent's tools: what Claude may ask for.

There are two kinds of tools:
- Client tools (read_cv, read_job_posting, analyze_match, the company-list
  tools...) run here, on this computer. Claude can
  only *ask* for one (a `tool_use` block); the agent loop then calls
  `execute_tool`, which runs the matching Python function.
- Server tools (web_search, web_fetch) run on Anthropic's servers. The program
  only declares them; their calls and results arrive inside Claude's response.

To add a client tool: write the function, describe it in CLIENT_TOOLS (what
Claude sees), and register it in TOOL_FUNCTIONS (what the program runs).
"""

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import anthropic
from anthropic.types import ToolParam, ToolUnionParam, Usage, WebSearchTool20260318Param
from pydantic import ValidationError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from job_agent import companies, config, job_boards, matching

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


@dataclass
class ToolContext:
    """What a tool may need besides Claude's input.

    A tool gets it only if it asks for it, by having a parameter named `ctx`
    (like pytest fixtures). Claude can never set it.
    """

    client: anthropic.Anthropic
    # Tokens used by API calls that tools make themselves (e.g. analyze_match),
    # so the agent loop can add them to the request's cost.
    input_tokens: int = 0
    output_tokens: int = 0

    def add_usage(self, usage: Usage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens

    def take_usage(self) -> tuple[int, int]:
        """Return the tokens recorded so far, and reset the counters."""
        used = (self.input_tokens, self.output_tokens)
        self.input_tokens = self.output_tokens = 0
        return used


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


def analyze_match(job_title: str, company: str, job_description: str, ctx: ToolContext) -> str:
    """Compare one job with the CV and return the analysis as JSON text.

    The model checks each requirement of the job against the CV, and the code
    computes the score from those checks. The CV is read from the file here,
    never taken from Claude, so the analysis is based only on what the CV
    really says. See matching.py.
    """
    for name, value in (("job_title", job_title), ("company", company),
                        ("job_description", job_description)):
        if not isinstance(value, str):
            raise ToolError(f"{name} must be a string.")
    if len(job_description.strip()) < 50:
        raise ToolError(
            "The job description is empty or too short. Fetch the posting, "
            "or ask the user to paste its full text."
        )
    cv_text = read_cv()

    try:
        response = matching.request_match_analysis(
            ctx.client, cv_text, job_title, company, job_description
        )
    except anthropic.APIError as error:
        raise ToolError(f"The analysis request failed: {error.message}") from error
    except ValidationError as error:
        # The answer did not fit the form (e.g. an unknown status). Rare, because
        # the API already enforces the schema; pydantic is the second check.
        raise ToolError(f"The analysis did not pass validation ({error.error_count()} errors).") from error

    ctx.add_usage(response.usage)  # we pay for this call, so count it
    analysis = response.parsed_output
    if analysis is None:
        raise ToolError(f"The analysis stopped early (stop_reason: {response.stop_reason}).")
    report = matching.build_report(analysis)
    logger.info(
        "Match score: %d/10 for %s at %s (%s)", report.score, job_title, company,
        report.how_the_score_was_computed.split(". A required")[0],
    )
    return report.model_dump_json(indent=2)


def read_job_posting(url: str) -> str:
    """Read one posting (or a company's open positions) from a supported job board.

    Says whether the posting is still open, and returns its full text. See
    job_boards.py for how each site is read.
    """
    if not isinstance(url, str):
        raise ToolError("url must be a string.")
    try:
        result = job_boards.read_posting(url.strip())
    except job_boards.JobBoardError as error:
        raise ToolError(str(error)) from error
    logger.info("Read %s", result.summary())
    return result.to_text()


def _company_tool(function: Callable[[], str]) -> str:
    """Run a company-list action, turning its expected errors into ToolError."""
    try:
        return function()
    except (job_boards.JobBoardError, companies.CompanyListError) as error:
        raise ToolError(str(error)) from error


def _check_text(value: object, label: str, max_length: int = 300) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{label} must be a non-empty string.")
    if len(value) > max_length:
        raise ToolError(f"{label} is too long (at most {max_length} characters).")
    return value.strip()


def scan_companies(level: str = "any", title_words: list[str] | None = None) -> str:
    """Scan the job boards of the companies on both lists."""
    if level not in companies.LEVELS:
        raise ToolError(f"level must be one of: {', '.join(companies.LEVELS)}.")
    if title_words is not None:
        if not isinstance(title_words, list) or not 1 <= len(title_words) <= 20:
            raise ToolError("title_words must be a list of 1 to 20 words.")
        title_words = [_check_text(word, "Each title word", 40) for word in title_words]
    return _company_tool(lambda: companies.scan(level, title_words).to_text())


def find_company(name: str, url: str | None = None) -> str:
    """Find a company's job board by name (free guess) or from a link."""
    name = _check_text(name, "name", 100)
    if url is not None:
        url = _check_text(url, "url")

    def find() -> str:
        board = companies.find_board(name, url)
        if board is not None:
            return companies.describe_board(board) + (
                "\nShow this to the user and ask them to confirm it is the right company "
                "before calling add_company."
            )
        if url:
            return "No company job board was found at this link."
        return (
            f"No Greenhouse board was found by guessing from the name '{name}'. Next: use "
            "web_search once to find the company's job page on comeet.com or greenhouse.io, "
            "then call find_company again with the name and the link. If nothing is found, "
            "tell the user the company probably uses another hiring system."
        )

    return _company_tool(find)


def add_company(board_url: str) -> str:
    """Save a company to the user's list (after the user confirmed it)."""
    board_url = _check_text(board_url, "board_url")

    def add() -> str:
        company, added = companies.add(board_url)
        if not added:
            return f"{company.name} is already on the company list."
        logger.info("Added company %s (%s)", company.name, company.board_url)
        return f"Added {company.name} ({company.source}) to the user's company list."

    return _company_tool(add)


def remove_company(name: str) -> str:
    """Remove a company from the user's list."""
    name = _check_text(name, "name", 100)

    def remove() -> str:
        company = companies.remove(name)
        logger.info("Removed company %s", company.name)
        return f"Removed {company.name} from the user's company list."

    return _company_tool(remove)


def list_companies() -> str:
    """Show both company lists."""
    return _company_tool(companies.describe_lists)


# --- What Claude sees ------------------------------------------------------

# Each client tool is described by a name, a description (Claude reads it to
# decide WHEN to use the tool, so it matters as much as a prompt) and a JSON
# Schema of its input. read_cv takes no input, so its schema has no properties.
CLIENT_TOOLS: list[ToolParam] = [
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
    {
        "name": "analyze_match",
        "description": (
            "Score how well one job fits the user's CV, from 1 to 10. Each requirement "
            "of the job is checked against the CV (met, partial or missing), and the "
            "program computes the score from those checks with a fixed formula. Returns "
            "the score, how it was computed, every requirement with its status and "
            "evidence, and what to emphasize. The tool reads the CV by itself, "
            "so there is no need to call read_cv before it. "
            "Use it when the user wants to know whether a job fits them. Pass the "
            "FULL job description, exactly as fetched or pasted - do not summarize it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "job_title": {"type": "string", "description": "The job title."},
                "company": {"type": "string", "description": "The company name, or 'unknown'."},
                "job_description": {
                    "type": "string",
                    "description": "The full text of the job posting.",
                },
            },
            "required": ["job_title", "company", "job_description"],
        },
    },
    {
        "name": "read_job_posting",
        "description": (
            "Read a job posting from Comeet (comeet.com/jobs/...) or Greenhouse "
            "(job-boards.greenhouse.io/... or boards.greenhouse.io/...; for the European "
            "site job-boards.eu.greenhouse.io use web_fetch). Says whether the "
            "posting is still open and returns its full text. For a closed posting it also "
            "lists the company's other open positions, and a link to a company page returns "
            "that list. Jobs outside the wanted country are left out. Use it for these "
            "sites instead of web_fetch, which cannot read Comeet pages. For other sites, "
            "use web_fetch."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The link, exactly as it appeared in the search results or the chat.",
                },
            },
            "required": ["url"],
        },
    },
    {
        "name": "scan_companies",
        "description": (
            "Read the job boards of the companies on the company lists (the default list and "
            "the user's list) and return their open technical positions (anything related to "
            "code: software, data, cyber, QA, DevOps...) in the wanted country. Every position "
            "it returns is open. Reading the boards needs no web search."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "level": {
                    "type": "string",
                    "enum": list(companies.LEVELS),
                    "description": (
                        "Experience level. entry: junior, student, intern. senior: senior, "
                        "lead, manager and up. mid: neither. Default: any."
                    ),
                },
                "title_words": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional: keep only positions with one of these words in the title. "
                        "Use broad role areas, e.g. [\"backend\", \"data\", \"security\"], "
                        "never languages or tools: titles rarely name them."
                    ),
                },
            },
        },
    },
    {
        "name": "find_company",
        "description": (
            "Find a company's job board on Comeet or Greenhouse, to add it to the user's "
            "company list. Call it with the name first: it guesses the board for free. If that "
            "finds nothing, find the board with web_search and call it again with the link. "
            "Returns what was found, for the user to confirm. It does not save anything."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The company name."},
                "url": {
                    "type": "string",
                    "description": "Optional: a Comeet or Greenhouse link of the company.",
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "add_company",
        "description": (
            "Save a company to the user's company list. Call it only after the user confirmed "
            "what find_company found."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "board_url": {
                    "type": "string",
                    "description": "The job board link that find_company returned.",
                },
            },
            "required": ["board_url"],
        },
    },
    {
        "name": "remove_company",
        "description": "Remove a company from the user's company list.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "The company name."}},
            "required": ["name"],
        },
    },
    {
        "name": "list_companies",
        "description": "Show the companies on the default list and on the user's list.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

# Server tools: Anthropic runs them. "allowed_callers": ["direct"] turns off
# "dynamic filtering" (where Claude runs code to filter results first): the
# responses stay simpler, and with a cheap model the extra tokens cost little.
def _web_search_tool() -> WebSearchTool20260318Param:
    tool: WebSearchTool20260318Param = {
        "type": "web_search_20260318",
        "name": "web_search",
        "max_uses": config.WEB_SEARCH_MAX_USES,
        "user_location": config.WEB_SEARCH_LOCATION,
        "allowed_callers": ["direct"],
    }
    if config.WEB_SEARCH_ALLOWED_DOMAINS:
        tool["allowed_domains"] = config.WEB_SEARCH_ALLOWED_DOMAINS
    return tool


SERVER_TOOLS: list[ToolUnionParam] = [
    _web_search_tool(),
    {
        "type": "web_fetch_20260318",
        "name": "web_fetch",
        "max_uses": config.WEB_FETCH_MAX_USES,
        "max_content_tokens": config.WEB_FETCH_MAX_CONTENT_TOKENS,
        "blocked_domains": config.WEB_FETCH_BLOCKED_DOMAINS,
        "allowed_callers": ["direct"],
    },
]

# Everything sent to Claude in the `tools` parameter.
TOOLS: list[ToolUnionParam] = [*CLIENT_TOOLS, *SERVER_TOOLS]

# --- What the program runs -------------------------------------------------

# Client tool name (as Claude asks for it) -> the Python function that runs it.
TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "read_cv": read_cv,
    "analyze_match": analyze_match,
    "read_job_posting": read_job_posting,
    "scan_companies": scan_companies,
    "find_company": find_company,
    "add_company": add_company,
    "remove_company": remove_company,
    "list_companies": list_companies,
}


def execute_tool(name: str, tool_input: object, ctx: ToolContext | None = None) -> ToolOutcome:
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
    if "ctx" in tool_input:
        return ToolOutcome(f"Error: invalid input for {name}: unexpected argument 'ctx'.", True)

    arguments = dict(tool_input)
    signature = inspect.signature(function)
    if "ctx" in signature.parameters:  # the tool asked for the context
        arguments["ctx"] = ctx

    # Check the input against the function's parameters BEFORE calling it, so
    # bad input from Claude (a missing or unexpected argument) gets a clear message.
    try:
        signature.bind(**arguments)
    except TypeError as error:
        return ToolOutcome(f"Error: invalid input for {name}: {error}", True)

    try:
        result = function(**arguments)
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
