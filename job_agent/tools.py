"""The agent's tools: what Claude may ask for.

There are two kinds of tools:
- Client tools (read_cv, read_job_posting, analyze_match, the company-list
  and job-tracker tools...) run here, on this computer. Claude can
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

from job_agent import companies, config, database, job_boards, matching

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


def analyze_match(
    job_title: str,
    company: str,
    ctx: ToolContext,
    job_description: str | None = None,
    url: str | None = None,
    job_id: int | None = None,
) -> str:
    """Compare one job with the CV and return the analysis as JSON text.

    The model checks each requirement of the job against the CV, and the code
    computes the score from those checks. The CV is read from the file here,
    never taken from Claude, so the analysis is based only on what the CV
    really says. See matching.py.

    For a saved job, job_id is enough: the text comes from the database, so
    Claude does not have to copy the whole posting (output tokens cost money).
    Every analysis is saved, and the job tracker shows the latest score.
    """
    for name, value in (("job_title", job_title), ("company", company)):
        if not isinstance(value, str):
            raise ToolError(f"{name} must be a string.")
    if job_description is not None and not isinstance(job_description, str):
        raise ToolError("job_description must be a string.")
    if url is not None:
        url = _check_url(url)
    if job_id is not None:
        job_id = _check_job_id(job_id)
        job = _run(lambda: database.get_job(job_id))
        job_description = job_description or job.description
        url = url or job.url
        if not job_description.strip():
            raise ToolError(
                f"No posting text is saved for job #{job.id}. Read the posting (read_job_posting "
                "or web_fetch), or ask the user to paste it."
            )
    if job_description is None or len(job_description.strip()) < 50:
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
    report_json = report.model_dump_json(indent=2)
    try:
        database.save_analysis(job_title, company, job_description, report.score, report_json, url, job_id)
    except database.TrackerError as error:
        # The analysis was paid for: give it to Claude even if it could not be saved.
        logger.warning("The analysis was not saved: %s", error)
    logger.info(
        "Match score: %d/10 for %s at %s (%s)", report.score, job_title, company,
        report.how_the_score_was_computed.split(". A required")[0],
    )
    return report_json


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


def _run[T](function: Callable[[], T]) -> T:
    """Run a company-list or job-tracker action, turning its expected errors into ToolError."""
    try:
        return function()
    except (job_boards.JobBoardError, companies.CompanyListError, database.TrackerError) as error:
        raise ToolError(str(error)) from error


def _check_text(value: object, label: str, max_length: int = 300) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{label} must be a non-empty string.")
    if len(value) > max_length:
        raise ToolError(f"{label} is too long (at most {max_length} characters).")
    return value.strip()


def _optional_text(value: object, label: str, max_length: int) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ToolError(f"{label} must be a string.")
    if len(value) > max_length:
        raise ToolError(f"{label} is too long (at most {max_length:,} characters).")
    return value.strip()


def _check_url(value: object) -> str:
    url = _check_text(value, "url", 500)
    if not url.startswith(("https://", "http://")):
        raise ToolError("url must be a full link that starts with https://.")
    return url


def _check_status(value: object) -> str:
    if value not in database.STATUSES:
        raise ToolError(f"status must be one of: {', '.join(database.STATUSES)}.")
    return str(value)


def _check_job_id(value: object) -> int:
    # bool is a kind of int in Python, so without the second check True would pass as job 1.
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ToolError("job_id must be a job number from list_jobs (a whole number).")
    return value


def scan_companies(
    level: str = "any", title_words: list[str] | None = None, only_new: bool = False
) -> str:
    """Scan the job boards of the companies on both lists."""
    if level not in companies.LEVELS:
        raise ToolError(f"level must be one of: {', '.join(companies.LEVELS)}.")
    if title_words is not None:
        if not isinstance(title_words, list) or not 1 <= len(title_words) <= 20:
            raise ToolError("title_words must be a list of 1 to 20 words.")
        title_words = [_check_text(word, "Each title word", 40) for word in title_words]
    if not isinstance(only_new, bool):
        raise ToolError("only_new must be true or false.")
    return _run(lambda: companies.scan(level, title_words, only_new).to_text())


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

    return _run(find)


def add_company(board_url: str) -> str:
    """Save a company to the user's list (after the user confirmed it)."""
    board_url = _check_text(board_url, "board_url")

    def add() -> str:
        company, added = companies.add(board_url)
        if not added:
            return f"{company.name} is already on the company list."
        logger.info("Added company %s (%s)", company.name, company.board_url)
        return f"Added {company.name} ({company.source}) to the user's company list."

    return _run(add)


def remove_company(name: str) -> str:
    """Remove a company from the user's list."""
    name = _check_text(name, "name", 100)

    def remove() -> str:
        company = companies.remove(name)
        logger.info("Removed company %s", company.name)
        return f"Removed {company.name} from the user's company list."

    return _run(remove)


def list_companies() -> str:
    """Show both company lists."""
    return _run(companies.describe_lists)


def _read_posting_text(url: str) -> tuple[str, str]:
    """(text, location) of an open Comeet or Greenhouse posting, read for free.

    Returns ("", "") for other sites, a closed posting or a failed read: the job
    is then saved without its text, which is fine for tracking it.
    """
    try:
        posting = job_boards.read_posting(url)
    except job_boards.JobBoardError as error:
        logger.info("The posting text was not read: %s", error)
        return "", ""
    if not isinstance(posting, job_boards.JobPosting) or not posting.is_open:
        return "", ""
    text = "\n\n".join(f"{heading}:\n{body}" for heading, body in posting.sections if body)
    return text, posting.location


def save_job(
    title: str,
    company: str,
    url: str | None = None,
    location: str | None = None,
    description: str | None = None,
    notes: str | None = None,
    status: str | None = None,
) -> str:
    """Save a job in the user's job tracker, or update a saved one (only when the user asks)."""
    title = _check_text(title, "title", 200)
    company = _check_text(company, "company", 100)
    url = _check_url(url) if url is not None else None
    location = _optional_text(location, "location", 100)
    notes = _optional_text(notes, "notes", 1000)
    description = _optional_text(description, "description", config.MAX_JOB_DESCRIPTION_CHARS)
    if status is not None:
        status = _check_status(status)
    read_from_board = False
    if url and not description:
        # The program reads the text itself, for free, instead of Claude copying it.
        description, board_location = _read_posting_text(url)
        location = location or board_location
        read_from_board = bool(description)

    def save() -> str:
        result = database.save_job(title, company, url, location, description, notes, status)
        job = result.job
        logger.info("Saved job #%d: %s at %s (%s)", job.id, job.title, job.company, job.status)
        if result.created:
            message = f"Saved job #{job.id}: {job.title} at {job.company} (status: {job.status})."
        elif result.changes:
            message = (
                f"This job was already saved as #{job.id}. Updated: {', '.join(result.changes)} "
                f"(status: {job.status})."
            )
        else:
            message = f"This job was already saved as #{job.id} (status: {job.status}). Nothing changed."
        if not job.description:
            return message + (
                " No posting text is saved: that is fine for tracking, but ranking the job or "
                "writing a cover letter for it needs the text."
            )
        from_board = read_from_board and (result.created or "posting text" in result.changes)
        return message + " Its posting text is saved" + (" (read from the job board)." if from_board else ".")

    return _run(save)


def list_jobs(status: str | None = None, company: str | None = None) -> str:
    """Show the saved jobs, optionally only one status or one company."""
    if status is not None:
        status = _check_status(status)
    if company is not None:
        company = _check_text(company, "company", 100)
    return _run(lambda: database.describe_jobs(status, company))


def update_status(job_id: int, status: str, note: str | None = None) -> str:
    """Change a saved job's status (only when the user says what happened)."""
    job_id = _check_job_id(job_id)
    status = _check_status(status)
    note = _optional_text(note, "note", 500)

    def update() -> str:
        job, old_status = database.update_status(job_id, status, note)
        logger.info("Job #%d: %s -> %s", job.id, old_status, status)
        added = " The note was added." if note else ""
        if old_status == status:
            return f"Job #{job.id} ({job.title} at {job.company}) already has status {status}.{added}"
        return f"Job #{job.id} ({job.title} at {job.company}): {old_status} -> {status}.{added}"

    return _run(update)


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
            "FULL job description, exactly as fetched or pasted - do not summarize it. "
            "For a job saved in the tracker with its text, pass job_id instead of the "
            "description. Each result is saved, and the tracker shows the score."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "job_title": {"type": "string", "description": "The job title."},
                "company": {"type": "string", "description": "The company name, or 'unknown'."},
                "job_description": {
                    "type": "string",
                    "description": "The full text of the job posting. Not needed with job_id.",
                },
                "url": {"type": "string", "description": "Optional: the posting's link, if it has one."},
                "job_id": {
                    "type": "integer",
                    "description": "Optional: the number of a saved job (from list_jobs). Its saved text is used.",
                },
            },
            "required": ["job_title", "company"],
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
                "only_new": {
                    "type": "boolean",
                    "description": (
                        "Optional: true to keep only positions that no earlier scan saw (new "
                        "on the boards). Default: false."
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
    {
        "name": "save_job",
        "description": (
            "Save a job in the user's job tracker, or update a saved one. Use it only when the "
            "user asks to save or track a job. Any job can be saved: one you found, one the user "
            "pasted, or only a title and a company the user named, without a link or text (e.g. "
            "a job they applied to elsewhere). For a Comeet or Greenhouse link the program reads "
            "the posting text by itself; pass description only when the user pasted the text. "
            "Pass status only from what the user said."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "The job title."},
                "company": {"type": "string", "description": "The company name."},
                "url": {"type": "string", "description": "Optional: the posting's link."},
                "location": {"type": "string", "description": "Optional: where the job is."},
                "description": {
                    "type": "string",
                    "description": "Optional: the full posting text the user pasted, exactly as pasted.",
                },
                "notes": {
                    "type": "string",
                    "description": "Optional: a short note from the user, e.g. who referred them.",
                },
                "status": {
                    "type": "string",
                    "enum": list(database.STATUSES),
                    "description": "Optional: the status the user said, e.g. applied. New jobs start as interesting.",
                },
            },
            "required": ["title", "company"],
        },
    },
    {
        "name": "list_jobs",
        "description": (
            "Show the jobs in the user's job tracker: number, title, company, status, match "
            "score (if analyzed), link, status history and notes. Optionally only one status or "
            "one company."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": list(database.STATUSES),
                    "description": "Optional: only jobs with this status.",
                },
                "company": {
                    "type": "string",
                    "description": "Optional: only jobs at companies whose name contains this.",
                },
            },
        },
    },
    {
        "name": "update_status",
        "description": (
            "Change the status of a saved job: interesting, applied, interview, rejected or "
            "offer. Use it only when the user says what happened (e.g. 'I got an interview'). "
            "Needs the job's number from list_jobs or save_job."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "integer", "description": "The job's number (#) from list_jobs."},
                "status": {"type": "string", "enum": list(database.STATUSES)},
                "note": {"type": "string", "description": "Optional: a short note, e.g. the interview date."},
            },
            "required": ["job_id", "status"],
        },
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
    "save_job": save_job,
    "list_jobs": list_jobs,
    "update_status": update_status,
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
