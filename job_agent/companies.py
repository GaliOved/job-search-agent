"""Company lists, and a scan of their job boards.

Web search finds many postings that have already closed. A company's own job
board (on Comeet or Greenhouse) only shows positions that are open right now,
so the agent also scans the boards of companies it knows. There are two lists,
like two address books:

- The default list (default_companies.json, in this repository), chosen for
  the project. Company names and job-board links are public information.
- The user's list (private/companies.json, ignored by git): companies the user
  added by name. Stage 5 moves it into the SQLite database.

Adding a company by name: find_board() first guesses the company's Greenhouse
board from its name, which is free. If that fails, Claude searches the web for
the company's board and calls find_board() again with the link. The user
confirms what was found before add() saves it.

scan() reads every board on both lists and keeps the positions that fit: in
the wanted country, with a word like "junior" or "student" in the title.
Reading the boards costs no API tokens; only the short list goes to Claude.
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from job_agent import config, job_boards
from job_agent.job_boards import CompanyPositions, JobBoardError, PositionSummary

logger = logging.getLogger(__name__)

DEFAULT_COMPANIES_PATH = Path(__file__).with_name("default_companies.json")


class CompanyListError(Exception):
    """A company list problem. The message is shown to Claude."""


@dataclass(frozen=True)
class Company:
    name: str
    source: str  # "Comeet" or "Greenhouse"
    board_url: str  # the company's list of open positions


# --- The two lists ----------------------------------------------------------


def _load(path: Path) -> list[Company]:
    if not path.exists():
        return []
    try:
        return [Company(**item) for item in json.loads(path.read_text(encoding="utf-8"))]
    except (json.JSONDecodeError, TypeError) as error:
        raise CompanyListError(f"The company list {path.name} is damaged: {error}") from error


def default_companies() -> list[Company]:
    return _load(DEFAULT_COMPANIES_PATH)


def user_companies() -> list[Company]:
    return _load(config.USER_COMPANIES_PATH)


def _save_user_companies(companies: list[Company]) -> None:
    path = config.USER_COMPANIES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps([asdict(company) for company in companies], indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def all_companies() -> list[Company]:
    """Both lists, without duplicates."""
    result: dict[str, Company] = {}
    for company in [*default_companies(), *user_companies()]:
        result.setdefault(company.board_url, company)
    return list(result.values())


def _on_a_list(board_url: str) -> Company | None:
    return next((company for company in all_companies() if company.board_url == board_url), None)


# --- Finding a company's job board -------------------------------------------

# Words that companies often leave out of their Greenhouse board name.
_NAME_FILLER = {"ltd", "inc", "israel", "technologies", "technology", "the"}


def greenhouse_guesses(name: str) -> list[str]:
    """Likely Greenhouse board names for a company, e.g. "Cato Networks" -> catonetworks."""
    words = re.findall(r"[a-z0-9]+", name.lower())
    core = [word for word in words if word not in _NAME_FILLER] or words
    guesses = ["".join(core), "-".join(core), "".join(words)]
    return list(dict.fromkeys(guess for guess in guesses if guess))  # no duplicates, same order


def find_board(name: str, url: str | None = None) -> CompanyPositions | None:
    """Find a company's job board: from a link if given, else by guessing. None if not found."""
    if url:
        result = job_boards.read_posting(job_boards.company_board_url(url))
        return result if isinstance(result, CompanyPositions) else None
    for guess in greenhouse_guesses(name):
        board = job_boards.find_greenhouse_board(guess)
        if board is not None:
            return board
    return None


def title_fits(position: PositionSummary, words: tuple[str, ...] | list[str]) -> bool:
    """Does one of the words appear (as a whole word) in the title or experience level?"""
    if not words:
        return True
    pattern = r"\b(?:" + "|".join(re.escape(word) for word in words) + r")\b"
    return re.search(pattern, f"{position.title} {position.experience_level}", re.IGNORECASE) is not None


def describe_board(board: CompanyPositions) -> str:
    """What was found, for the user to confirm before the company is added."""
    wanted = board.wanted()
    fitting = [position for position in wanted if title_fits(position, config.SCAN_TITLE_WORDS)]
    where = f" in {config.JOB_COUNTRY}" if config.JOB_COUNTRY else ""
    lines = [
        f"Found: {board.company} ({board.source})",
        f"Job board: {board.url}",
        f"Open positions{where}: {len(wanted)} (of {len(board.positions)} in all)",
        f"Junior, student or intern positions among them: {len(fitting)}",
    ]
    if wanted:
        lines.append("Examples: " + "; ".join(position.title for position in wanted[:3]))
    on_list = _on_a_list(board.url)
    if on_list:
        lines.append(f"This company is already on the list (as {on_list.name}).")
    return "\n".join(lines)


# --- Changing the user's list ------------------------------------------------


def add(url: str) -> tuple[Company, bool]:
    """Save a company to the user's list. Returns (company, False) if it was already listed.

    The board is read again, so the saved name comes from the job board itself,
    not from Claude, and only a board that really exists is saved.
    """
    board_url = job_boards.company_board_url(url)
    existing = _on_a_list(board_url)
    if existing:
        return existing, False
    board = job_boards.read_posting(board_url)
    if not isinstance(board, CompanyPositions):
        raise JobBoardError("No company job board was found at this link.")
    company = Company(board.company, board.source, board_url)
    _save_user_companies([*user_companies(), company])
    return company, True


def remove(name: str) -> Company:
    """Remove a company from the user's list, by name (any case)."""
    key = name.strip().lower()
    companies = user_companies()
    found = [company for company in companies if company.name.lower() == key]
    if not found:
        if any(company.name.lower() == key for company in default_companies()):
            raise CompanyListError(
                f"{name} is on the default list, which is changed in default_companies.json, "
                "not from the chat."
            )
        raise CompanyListError(f"{name} is not on the user's company list.")
    _save_user_companies([company for company in companies if company not in found])
    return found[0]


def describe_lists() -> str:
    def lines(companies: list[Company]) -> list[str]:
        return [f"- {c.name} ({c.source}): {c.board_url}" for c in companies] or ["(empty)"]

    return "\n".join([
        "Default list (chosen for the project):",
        *lines(default_companies()),
        "",
        "The user's list (companies the user added):",
        *lines(user_companies()),
    ])


# --- Scanning the boards ------------------------------------------------------


@dataclass
class ScanResult:
    words: tuple[str, ...] | list[str]
    companies: int = 0
    matches: list[tuple[str, PositionSummary]] = field(default_factory=list)  # (company, position)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (company, why)

    def to_text(self) -> str:
        if self.companies == 0:
            return "There are no companies on the lists yet. The user can add companies by name."
        where = f" in {config.JOB_COUNTRY}" if config.JOB_COUNTRY else ""
        words = ", ".join(self.words) if self.words else "(any title)"
        matches = sorted(self.matches, key=lambda match: match[1].updated, reverse=True)
        limit = config.SCAN_MAX_LISTED
        lines = [
            f"Scanned the job boards of {self.companies} companies for open positions{where} "
            f"with one of these words in the title: {words}.",
            f"Found {len(matches)} (all of them are open):",
            *[f"{company} | {position.line()}" for company, position in matches[:limit]],
        ]
        if len(matches) > limit:
            lines.append(f"... and {len(matches) - limit} more")
        if self.failed:
            lines.append("Could not read: " + "; ".join(f"{name} ({why})" for name, why in self.failed))
        return "\n".join(lines)


def _read_board(company: Company) -> CompanyPositions:
    result = job_boards.read_posting(company.board_url)
    if not isinstance(result, CompanyPositions):
        raise JobBoardError("its job board was not found")
    return result


def scan(words: tuple[str, ...] | list[str] | None = None) -> ScanResult:
    """Read every company's board (a few at a time) and keep the positions that fit."""
    words = config.SCAN_TITLE_WORDS if words is None else words
    companies = all_companies()
    result = ScanResult(words=words, companies=len(companies))
    with ThreadPoolExecutor(max_workers=config.SCAN_MAX_WORKERS) as pool:
        futures = [(company, pool.submit(_read_board, company)) for company in companies]
        for company, future in futures:
            try:
                board = future.result()
            except JobBoardError as error:
                logger.info("Scan: could not read %s: %s", company.name, error)
                result.failed.append((company.name, str(error)))
                continue
            result.matches += [
                (company.name, position) for position in board.wanted() if title_fits(position, words)
            ]
    logger.info("Scan: %d companies, %d matches", result.companies, len(result.matches))
    return result
