"""Company lists, and a scan of their job boards.

Web search finds many postings that have already closed. A company's own job
board (on Comeet or Greenhouse) only shows positions that are open right now,
so the agent also scans the boards of companies it knows. There are two lists,
like two address books:

- The default list (default_companies.json, in this repository), chosen for
  the project. Company names and job-board links are public information.
- The user's list: companies the user added by name. It is private, so it
  lives in the SQLite database in private/ (see database.py).

Adding a company by name: find_board() first guesses the company's Greenhouse
board from its name, which is free. If that fails, Claude searches the web for
the company's board and calls find_board() again with the link. The user
confirms what was found before add() saves it.

scan() reads every board on both lists and keeps the positions that fit:
technical (related to code), in the wanted country, and optionally at one
experience level or with certain words in the title. Reading the boards costs
no API tokens; only the list of matches goes to Claude. The scan also marks
the positions that earlier scans did not see (NEW), and the ones the user
already saved in the job tracker.
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from job_agent import config, database, job_boards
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
    return [Company(name, source, board_url) for name, source, board_url in database.user_companies()]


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


# --- Which positions fit --------------------------------------------------------

LEVELS = ("any", "entry", "mid", "senior")


def has_word(text: str, words: tuple[str, ...] | list[str]) -> bool:
    """Does one of the words appear in the text as a whole word (any case)?"""
    # Not \b: it fails next to "+" or "#", so "C++" and "C#" would never match.
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(word) for word in words) + r")(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def is_technical(position: PositionSummary) -> bool:
    """A hi-tech position related to code (software, data, cyber, QA...)."""
    return has_word(position.title, config.TECH_ROLE_WORDS) and not has_word(
        position.title, config.NON_TECH_WORDS
    )


def level_fits(position: PositionSummary, level: str) -> bool:
    """entry: junior, student, intern. senior: senior, lead, manager and up. mid: neither.

    The title decides when it names a level; otherwise the board's experience
    level does. (One board marked a "Senior ... Engineer" as "Junior-Mid".)
    """
    entry = has_word(position.title, config.ENTRY_LEVEL_WORDS)
    senior = has_word(position.title, config.SENIOR_LEVEL_WORDS)
    if not entry and not senior:
        entry = has_word(position.experience_level, config.ENTRY_LEVEL_WORDS)
        senior = has_word(position.experience_level, config.SENIOR_LEVEL_WORDS)
    return {"any": True, "entry": entry, "senior": senior, "mid": not entry and not senior}[level]


def has_title_word(title: str, words: list[str]) -> bool:
    """Like has_word, but "backend" also finds "Back-End" (and "full-stack" finds "Fullstack").

    The title is checked twice: as it is, and without hyphens. Not only without
    them: "AI-Security" without its hyphen is "AISecurity", where "security" is
    no longer a whole word.
    """
    without = [word.replace("-", "") for word in words]
    return has_word(title, words) or has_word(title.replace("-", ""), without)


def fits(position: PositionSummary, level: str = "any", title_words: list[str] | None = None) -> bool:
    return (
        is_technical(position)
        and level_fits(position, level)
        and (not title_words or has_title_word(position.title, title_words))
    )


def describe_board(board: CompanyPositions) -> str:
    """What was found, for the user to confirm before the company is added."""
    wanted = board.wanted()
    technical = [position for position in wanted if is_technical(position)]
    entry = [position for position in technical if level_fits(position, "entry")]
    where = f" in {config.JOB_COUNTRY}" if config.JOB_COUNTRY else ""
    lines = [
        f"Found: {board.company} ({board.source})",
        f"Job board: {board.url}",
        f"Open positions{where}: {len(wanted)} (of {len(board.positions)} in all)",
        f"Technical positions among them: {len(technical)}, of them entry level: {len(entry)}",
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
    database.add_user_company(company.name, company.source, company.board_url)
    return company, True


def remove(name: str) -> Company:
    """Remove a company from the user's list, by name (any case)."""
    key = name.strip().lower()
    found = [company for company in user_companies() if company.name.lower() == key]
    if not found:
        if any(company.name.lower() == key for company in default_companies()):
            raise CompanyListError(
                f"{name} is on the default list, which is changed in default_companies.json, "
                "not from the chat."
            )
        raise CompanyListError(f"{name} is not on the user's company list.")
    for company in found:
        database.remove_user_company(company.board_url)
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
    level: str = "any"
    title_words: list[str] | None = None
    companies: int = 0
    matches: list[tuple[str, PositionSummary]] = field(default_factory=list)  # (company, position)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (company, why)
    # Technical positions at this level without the title words. When the whole
    # list is short, they are listed too, after the matches: the words then only
    # decide the order, so no job is lost because its title leaves out a word.
    others: list[tuple[str, PositionSummary]] = field(default_factory=list)
    only_new: bool = False  # only positions that earlier scans did not see
    first_scan: bool = False  # no earlier scan: nothing can be new yet
    new_urls: set[str] = field(default_factory=set)  # positions no earlier scan saw
    saved: dict[str, str] = field(default_factory=dict)  # url -> status in the job tracker

    def to_text(self) -> str:
        if self.companies == 0:
            return "There are no companies on the lists yet. The user can add companies by name."
        where = f" in {config.JOB_COUNTRY}" if config.JOB_COUNTRY else ""
        words = f", title words: {', '.join(self.title_words)}" if self.title_words else ""
        new = ", only new positions" if self.only_new else ""
        matches = _newest_first(self.matches)
        limit = config.SCAN_MAX_LISTED
        lines = [
            f"Scanned the job boards of {self.companies} companies for open technical "
            f"positions{where} (level: {self.level}{words}{new}). All of them are open now, "
            "whatever their date.",
        ]
        if self.only_new and self.first_scan:
            lines.append(
                "This is the first scan, so no position can be new yet. From now on, positions "
                "that a scan finds for the first time are marked NEW."
            )
        others_listed = self.others if len(matches) + len(self.others) <= limit else []
        shown = [*matches[:limit], *others_listed]
        if any(position.url in self.new_urls or position.url in self.saved for _, position in shown):
            lines.append(
                "NEW: no earlier scan saw it. saved: already in the user's job tracker, with its status."
            )
        lines += [
            f"Found {len(matches)}" + (" with the title words" if self.title_words else "") + ", newest first:",
            *[self._line(match) for match in matches[:limit]],
        ]
        if len(matches) > limit:
            lines.append(
                f"... and {len(matches) - limit} more. To see others, scan again with a "
                "level or title_words that match the user's request."
            )
        if self.others and len(matches) + len(self.others) <= limit:
            lines += [
                "",
                f"Other technical positions at this level ({len(self.others)}), without the "
                "title words - titles often leave out the area, so check them too:",
                *[self._line(other) for other in _newest_first(self.others)],
            ]
        elif self.others:
            lines.append(
                f"Note: {len(self.others)} other technical positions at this level do not "
                "have these title words. Titles often leave out the area or the language, so "
                "if few positions were found, scan again with broader words or none."
            )
        if self.failed:
            lines.append("Could not read: " + "; ".join(f"{name} ({why})" for name, why in self.failed))
        return "\n".join(lines)

    def _line(self, match: tuple[str, PositionSummary]) -> str:
        company, position = match
        marks = " | NEW" if position.url in self.new_urls else ""
        if position.url in self.saved:
            marks += f" | saved: {self.saved[position.url]}"
        return f"{company} | {position.line()}{marks}"


def _newest_first(matches: list[tuple[str, PositionSummary]]) -> list[tuple[str, PositionSummary]]:
    return sorted(matches, key=lambda match: match[1].updated, reverse=True)


def _read_board(company: Company) -> CompanyPositions:
    result = job_boards.read_posting(company.board_url)
    if not isinstance(result, CompanyPositions):
        raise JobBoardError("its job board was not found")
    return result


def scan(level: str = "any", title_words: list[str] | None = None, only_new: bool = False) -> ScanResult:
    """Read every company's board (a few at a time) and keep the positions that fit."""
    if level not in LEVELS:
        raise CompanyListError(f"level must be one of: {', '.join(LEVELS)}.")
    companies = all_companies()
    result = ScanResult(level=level, title_words=title_words, companies=len(companies), only_new=only_new)
    # Every technical position read, at any level: remembered, so that a later
    # scan (at any level) can tell which positions are new.
    seen: list[tuple[str, str, str]] = []
    with ThreadPoolExecutor(max_workers=config.SCAN_MAX_WORKERS) as pool:
        futures = [(company, pool.submit(_read_board, company)) for company in companies]
        for company, future in futures:
            try:
                board = future.result()
            except JobBoardError as error:
                logger.info("Scan: could not read %s: %s", company.name, error)
                result.failed.append((company.name, str(error)))
                continue
            for position in board.wanted():
                if is_technical(position):
                    seen.append((company.name, position.title, position.url))
                if fits(position, level, title_words):
                    result.matches.append((company.name, position))
                elif title_words and fits(position, level):
                    result.others.append((company.name, position))

    result.new_urls, result.first_scan = database.record_seen(seen)
    if only_new:
        result.matches = [m for m in result.matches if m[1].url in result.new_urls]
        result.others = [o for o in result.others if o[1].url in result.new_urls]
    result.saved = database.saved_statuses(
        [(name, position.title, position.url) for name, position in [*result.matches, *result.others]]
    )
    logger.info(
        "Scan: %d companies, %d matches, %d new", result.companies, len(result.matches), len(result.new_urls)
    )
    return result
