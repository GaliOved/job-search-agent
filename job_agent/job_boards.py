"""Read job postings from job-board systems, one adapter per site.

Every site keeps its postings in a different way, so each supported site has
its own small adapter (like a key on a key ring):

- Comeet (comeet.com/jobs/...): the page loads the job text with JavaScript,
  which Claude's web fetch tool cannot run. But the same data is embedded in
  the page as JSON (POSITION_DATA), so the adapter reads it from there. When
  a posting has closed, POSITION_DATA is null.
- Greenhouse (job-boards.greenhouse.io/...): Greenhouse offers a public,
  official Job Board API. A closed posting returns 404 there.

A link to a company page (not to one posting) returns the company's list of
open positions instead. When a posting has closed, the result also lists the
company's other open positions, so the agent can offer something similar.

Only jobs in config.JOB_COUNTRY are wanted: a posting elsewhere comes back
without its text, and lists leave such positions out. This is done here, in
code, so it does not depend on Claude remembering a rule.

Rules this module keeps:
- It only reads the hosts of the supported sites. That also means Claude
  cannot use it to send data to any other site.
- It checks each site's robots.txt before reading, and reads one page at a
  time, only when the agent asks - like a browser would.
- It never logs in, applies or sends anything: it only reads public pages.

Adding a site means adding one adapter function and listing it in ADAPTERS.
"""

import html
import json
import logging
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, NamedTuple
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from job_agent import config


logger = logging.getLogger(__name__)


class JobBoardError(Exception):
    """A posting could not be read. The message is shown to Claude."""


# --- Is a job in the wanted country? -----------------------------------------


def in_job_country(location: str, country_code: str = "") -> bool | None:
    """Is this location in config.JOB_COUNTRY? None if the location is unknown."""
    if config.JOB_COUNTRY is None:
        return True
    if country_code and country_code.upper() == config.JOB_COUNTRY_CODE:
        return True
    if not location.strip():
        return False if country_code else None
    names = (config.JOB_COUNTRY, *config.JOB_COUNTRY_PLACES)
    # \b: whole words only, so "Lod" does not match "Lodz".
    pattern = r"\b(?:" + "|".join(re.escape(name) for name in names) + r")\b"
    return re.search(pattern, location, re.IGNORECASE) is not None


def _in_country_words() -> str:
    return f" in {config.JOB_COUNTRY}" if config.JOB_COUNTRY else ""


# --- Results ---------------------------------------------------------------


@dataclass
class JobPosting:
    """One job posting, or the fact that it is closed."""

    source: str  # e.g. "Comeet"
    url: str
    is_open: bool
    title: str = ""
    company: str = ""
    location: str = ""
    experience_level: str = ""
    updated: str = ""  # YYYY-MM-DD
    sections: list[tuple[str, str]] = field(default_factory=list)  # (heading, text)
    in_country: bool | None = None  # in config.JOB_COUNTRY? None: unknown
    # For a closed posting: the company's other open positions, if they could be read.
    company_positions: "CompanyPositions | None" = None

    def summary(self) -> str:
        if not self.is_open:
            others = ""
            if self.company_positions is not None:
                others = f", other open positions{_in_country_words()}: {len(self.company_positions.wanted())}"
            return f"{self.source} posting: closed ({self.url}){others}"
        if self.in_country is False:
            return f"{self.source} posting: {self.title} at {self.company} (open, outside {config.JOB_COUNTRY})"
        return f"{self.source} posting: {self.title} at {self.company} (open)"

    def to_text(self) -> str:
        lines = [f"Source: {self.source}"]
        if not self.is_open:
            lines.append("Status: CLOSED - this posting is no longer open.")
            if self.company:
                lines.append(f"Company: {self.company}")
            lines.append(f"Link: {self.url}")
            if self.company_positions is not None:
                lines += [
                    "",
                    f"Other open positions at this company{_in_country_words()}:",
                    *self.company_positions.position_lines(),
                ]
            return "\n".join(lines)
        if self.in_country is False:
            lines += [
                f"Status: OUTSIDE {config.JOB_COUNTRY.upper()} - the posting is open, but it is "
                f"in {self.location}. Only jobs in {config.JOB_COUNTRY} are wanted: leave it out.",
                f"Title: {self.title}",
                f"Link: {self.url}",
            ]
            return "\n".join(lines)
        lines.append("Status: OPEN")
        for label, value in (
            ("Title", self.title),
            ("Company", self.company),
            ("Location", self.location),
            ("Experience level", self.experience_level),
            ("Last updated", self.updated),
            ("Link", self.url),
        ):
            if value:
                lines.append(f"{label}: {value}")
        for heading, text in self.sections:
            if text:
                lines += ["", f"{heading}:", text]
        return "\n".join(lines)


class PositionSummary(NamedTuple):
    """One line in a company's list of open positions."""

    title: str
    location: str
    experience_level: str
    updated: str
    url: str
    in_country: bool | None  # in config.JOB_COUNTRY? None: unknown

    def line(self) -> str:
        details = [self.location, self.experience_level, self.updated and f"updated {self.updated}"]
        return " | ".join([self.title, *[detail for detail in details if detail], self.url])


@dataclass
class CompanyPositions:
    """A company's list of open positions (from a company page link)."""

    source: str
    company: str
    url: str
    positions: list[PositionSummary]

    def wanted(self) -> list[PositionSummary]:
        """Positions in the wanted country (or with an unknown location), newest first."""
        kept = [position for position in self.positions if position.in_country is not False]
        return sorted(kept, key=lambda position: position.updated, reverse=True)

    def position_lines(self) -> list[str]:
        positions = self.wanted()
        limit = config.JOB_BOARD_MAX_LISTED_POSITIONS
        lines = [position.line() for position in positions[:limit]] or ["(none)"]
        if len(positions) > limit:
            lines.append(f"... and {len(positions) - limit} more")
        left_out = len(self.positions) - len(positions)
        if left_out:
            noun, verb = ("positions", "were") if left_out > 1 else ("position", "was")
            lines.append(f"({left_out} {noun} outside {config.JOB_COUNTRY} {verb} left out.)")
        return lines

    def summary(self) -> str:
        return (
            f"{self.source} company page: {self.company}, "
            f"{len(self.wanted())} open positions{_in_country_words()}"
        )

    def to_text(self) -> str:
        return "\n".join([
            f"Source: {self.source}",
            f"Company page: {self.company}",
            f"Link: {self.url}",
            "",
            f"Open positions{_in_country_words()} (all of them are open):",
            *self.position_lines(),
        ])


ReadResult = JobPosting | CompanyPositions


# --- HTTP, with robots.txt --------------------------------------------------

_robots_cache: dict[str, RobotFileParser] = {}  # "https://host" -> its parsed robots.txt


def _http_get(url: str) -> tuple[int, str]:
    """GET a URL and return (HTTP status, body text).

    Raises JobBoardError if the site cannot be reached, if it redirects to
    another host, or if the page is too large.
    """
    host = urlsplit(url).netloc
    request = urllib.request.Request(url, headers={"User-Agent": config.JOB_BOARD_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=config.JOB_BOARD_TIMEOUT_SECONDS) as response:
            final = urlsplit(response.geturl())
            if final.netloc != host:
                raise JobBoardError(f"{host} redirected to another site, so the page was not read.")
            if final.path in ("", "/") and urlsplit(url).path not in ("", "/"):
                return 404, ""  # sent to the home page: the page no longer exists
            body = response.read(config.JOB_BOARD_MAX_PAGE_BYTES + 1)
            status = response.status
    except urllib.error.HTTPError as error:  # 404, 500... - the caller decides
        error.close()  # the error holds the open response: close it
        return error.code, ""
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise JobBoardError(f"Could not reach {host}: {reason}") from error
    if len(body) > config.JOB_BOARD_MAX_PAGE_BYTES:
        raise JobBoardError(f"The page at {host} is too large to read.")
    return status, body.decode("utf-8", errors="replace")


def _check_robots(url: str) -> None:
    """Raise JobBoardError unless the site's robots.txt lets us read this URL."""
    parts = urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}"
    parser = _robots_cache.get(root)
    if parser is None:
        status, body = _http_get(f"{root}/robots.txt")
        parser = RobotFileParser()
        if status == 200:
            parser.parse(body.splitlines())
        elif status in (401, 403):
            parser.disallow_all = True  # the site hides its rules: assume "no"
        elif 400 <= status < 500:
            parser.allow_all = True  # no robots.txt: no restrictions
        else:
            raise JobBoardError(
                f"Could not read the rules of {parts.netloc} (robots.txt, HTTP {status}), "
                "so the page was not read."
            )
        _robots_cache[root] = parser
    if not parser.can_fetch(config.JOB_BOARD_USER_AGENT, url):
        raise JobBoardError(f"{parts.netloc} does not allow automated reading of this page (robots.txt).")


def _get(url: str) -> str | None:
    """Read a page after checking robots.txt. Returns None if it is not found (404/410)."""
    _check_robots(url)
    status, body = _http_get(url)
    if status in (404, 410):
        return None
    if status != 200:
        raise JobBoardError(f"{urlsplit(url).netloc} answered with HTTP {status}.")
    return body


# --- Turning job-board HTML into plain text --------------------------------


class _TextExtractor(HTMLParser):
    """Collect the text of an HTML fragment, keeping paragraphs and list items."""

    BLOCK_TAGS = {"p", "div", "br", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section"}

    def __init__(self) -> None:
        super().__init__()  # convert_charrefs=True turns &amp; etc. into characters
        self.parts: list[str] = []
        self.skip_depth = 0  # inside <script> or <style>
        self.in_new_bullet = False  # just started an <li>: don't break the line yet

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in ("script", "style"):
            self.skip_depth += 1
        elif tag == "li":
            self.parts.append("\n- ")
            self.in_new_bullet = True
        elif tag in self.BLOCK_TAGS and not self.in_new_bullet:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag == "li" or tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if data.strip():
            self.in_new_bullet = False
        self.parts.append(data)


def html_to_text(markup: str) -> str:
    """Plain text from an HTML fragment: one line per paragraph, '- ' for list items."""
    extractor = _TextExtractor()
    extractor.feed(markup)
    extractor.close()
    lines = (" ".join(line.split()) for line in "".join(extractor.parts).splitlines())
    return "\n".join(line for line in lines if line and line != "-")


# --- Adapter: Comeet --------------------------------------------------------


def _embedded_json(page: str, name: str, required: bool = True) -> Any:
    """Read a JSON value the page assigns to a JavaScript variable, e.g. POSITION_DATA = {...}.

    If the variable is missing: raise JobBoardError, or return None when not required.
    """
    match = re.search(rf"\b{name}\s*=\s*", page)
    if match is None:
        if not required:
            return None
        raise JobBoardError(
            f"The Comeet page layout has changed ({name} not found). "
            "Ask the user to paste the job text."
        )
    try:
        value, _ = json.JSONDecoder().raw_decode(page, match.end())
    except json.JSONDecodeError as error:
        raise JobBoardError(f"Could not read the job data on the Comeet page ({name}).") from error
    return value


def _comeet_location(item: dict) -> str:
    location = (item.get("location") or {}).get("name") or ""
    workplace = item.get("workplace_type") or ""
    if location and workplace:
        return f"{location} ({workplace})"
    return location or workplace


def _comeet_in_country(item: dict) -> bool | None:
    location = item.get("location") or {}
    return in_job_country(location.get("name") or "", location.get("country") or "")


def _comeet_positions(company: str, company_url: str, items: list[dict]) -> CompanyPositions:
    return CompanyPositions(
        source="Comeet",
        company=company,
        url=company_url,
        positions=[
            PositionSummary(
                title=item.get("name") or "",
                location=_comeet_location(item),
                experience_level=item.get("experience_level") or "",
                updated=(item.get("time_updated") or "")[:10],
                url=item.get("url_comeet_hosted_page") or "",
                in_country=_comeet_in_country(item),
            )
            for item in items
        ],
    )


def _comeet_other_positions(page: str, company: str, company_url: str) -> CompanyPositions | None:
    """For a closed posting: the company's open positions, or None if they cannot be read."""
    try:
        items = _embedded_json(page, "COMPANY_POSITIONS_DATA", required=False)
        if items is not None:  # usually already on the closed posting's page
            return _comeet_positions(company, company_url, items)
        result = read_comeet(company_url)  # if not, read the company page
    except JobBoardError as error:
        logger.info("Could not list the open positions at %s: %s", company, error)
        return None
    return result if isinstance(result, CompanyPositions) else None


def _comeet_path(url: str) -> list[str]:
    path = [part for part in urlsplit(url).path.split("/") if part]
    if len(path) < 3 or path[0] != "jobs":
        raise JobBoardError("This Comeet link is not a job posting or a company page.")
    return path


def comeet_board_url(url: str) -> str:
    """The company page of a Comeet posting or company link."""
    return "https://www.comeet.com/" + "/".join(_comeet_path(url)[:3])


def read_comeet(url: str) -> ReadResult:
    """Comeet: /jobs/<company>/<company id> is a company page, plus /<slug>/<position id> a posting."""
    path = _comeet_path(url)
    company_url = comeet_board_url(url)
    page = _get(url)
    if page is None:
        if len(path) < 5:
            raise JobBoardError("This company has no job board on Comeet (anymore).")
        return JobPosting("Comeet", url, is_open=False)
    if re.search(r"<title>[^<]*consent", page, re.IGNORECASE):
        # A person has to agree to something first. Agreeing is the user's
        # decision, never the agent's, so stop here.
        raise JobBoardError(
            "Comeet shows a consent request instead of this page, so it cannot be read "
            "automatically. The user can open the link in a browser, or paste the job text."
        )
    company = (_embedded_json(page, "COMPANY_DATA", required=False) or {}).get("name") or path[1]

    if len(path) >= 5:  # one posting
        position = _embedded_json(page, "POSITION_DATA")
        if position is None:  # Comeet keeps the page, but without the job: it has closed
            return JobPosting(
                "Comeet", url, is_open=False, company=company,
                company_positions=_comeet_other_positions(page, company, company_url),
            )
        details = (position.get("custom_fields") or {}).get("details") or []
        return JobPosting(
            source="Comeet",
            url=url,
            is_open=True,
            title=position.get("name") or "",
            company=position.get("company_name") or company,
            location=_comeet_location(position),
            experience_level=position.get("experience_level") or "",
            updated=(position.get("time_updated") or "")[:10],
            sections=[
                (detail.get("name") or "Details", html_to_text(detail.get("value") or ""))
                for detail in details
            ],
            in_country=_comeet_in_country(position),
        )

    return _comeet_positions(company, url, _embedded_json(page, "COMPANY_POSITIONS_DATA") or [])


# --- Adapter: Greenhouse ----------------------------------------------------

GREENHOUSE_API = "https://boards-api.greenhouse.io/v1/boards"


def _greenhouse_parts(url: str) -> tuple[str, str | None]:
    """(board name, job id or None) from a Greenhouse link."""
    match = re.fullmatch(r"/([\w.-]+)(?:/jobs/(\d+))?/?", urlsplit(url).path)
    if match is None:
        raise JobBoardError("This Greenhouse link is not a job posting or a company job board.")
    board, job_id = match.groups()
    return board, job_id


def greenhouse_board_url(url: str) -> str:
    """The company job board of a Greenhouse posting or board link."""
    return f"https://job-boards.greenhouse.io/{_greenhouse_parts(url)[0]}"


def find_greenhouse_board(board: str) -> CompanyPositions | None:
    """A Greenhouse company's open positions by board name, or None if there is no such board."""
    if not re.fullmatch(r"[\w.-]+", board):
        return None
    return _greenhouse_board_or_none(board, f"https://job-boards.greenhouse.io/{board}")


def read_greenhouse(url: str) -> ReadResult:
    """Greenhouse: /<board> is a company page, /<board>/jobs/<id> a posting. Read via the public API."""
    board, job_id = _greenhouse_parts(url)
    board_url = greenhouse_board_url(url)

    if not job_id:
        return _greenhouse_board(board, url)

    body = _get(f"{GREENHOUSE_API}/{board}/jobs/{job_id}")
    if body is None:  # the API answers 404 for a closed posting
        try:
            others = _greenhouse_board(board, board_url)
        except JobBoardError as error:
            logger.info("Could not list the open positions at %s: %s", board, error)
            others = None
        company = others.company if others else board
        return JobPosting("Greenhouse", url, is_open=False, company=company, company_positions=others)
    job = json.loads(body)
    location = (job.get("location") or {}).get("name") or ""
    return JobPosting(
        source="Greenhouse",
        url=url,
        is_open=True,
        title=job.get("title") or "",
        company=job.get("company_name") or board,
        location=location,
        updated=(job.get("updated_at") or "")[:10],
        # The API sends the HTML escaped (&lt;p&gt;), so unescape it first.
        sections=[("Description", html_to_text(html.unescape(job.get("content") or "")))],
        in_country=in_job_country(location),
    )


def _greenhouse_board(board: str, url: str) -> CompanyPositions:
    """A Greenhouse company's open positions, from the public API."""
    result = _greenhouse_board_or_none(board, url)
    if result is None:
        raise JobBoardError(f"There is no Greenhouse job board named '{board}'.")
    return result


def _greenhouse_board_or_none(board: str, url: str) -> CompanyPositions | None:
    body = _get(f"{GREENHOUSE_API}/{board}/jobs")
    if body is None:
        return None
    try:
        jobs = json.loads(body).get("jobs") or []
    except (json.JSONDecodeError, AttributeError) as error:
        raise JobBoardError(f"Greenhouse sent an answer that could not be read for '{board}'.") from error
    positions = []
    for job in jobs:
        location = (job.get("location") or {}).get("name") or ""
        # Some companies set absolute_url to their own careers site, which
        # read_job_posting cannot read. The Greenhouse link always works.
        url = job.get("absolute_url") or ""
        if job.get("id"):
            url = f"https://job-boards.greenhouse.io/{board}/jobs/{job['id']}"
        positions.append(
            PositionSummary(
                title=job.get("title") or "",
                location=location,
                experience_level="",
                updated=(job.get("updated_at") or "")[:10],
                url=url,
                in_country=in_job_country(location),
            )
        )
    return CompanyPositions(
        source="Greenhouse",
        company=(jobs[0].get("company_name") if jobs else None) or board,
        url=url,
        positions=positions,
    )


# --- The key ring -----------------------------------------------------------


class Adapter(NamedTuple):
    name: str
    hosts: frozenset[str]
    read: Callable[[str], ReadResult]
    board_url: Callable[[str], str]  # posting or company link -> company page link


ADAPTERS = [
    Adapter("Comeet", frozenset({"www.comeet.com", "comeet.com"}), read_comeet, comeet_board_url),
    Adapter(
        "Greenhouse",
        frozenset({"job-boards.greenhouse.io", "boards.greenhouse.io"}),
        read_greenhouse,
        greenhouse_board_url,
    ),
]


def supported_sites() -> str:
    return " and ".join(adapter.name for adapter in ADAPTERS)


def _adapter_for(url: str) -> Adapter:
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise JobBoardError("The link must start with https://.")
    host = parts.netloc.lower()
    for adapter in ADAPTERS:
        if host in adapter.hosts:
            return adapter
    raise JobBoardError(
        f"This tool reads only {supported_sites()} links. For other sites, use web_fetch "
        "or ask the user to paste the job text."
    )


def read_posting(url: str) -> ReadResult:
    """Read a posting or a company page from a supported job board."""
    return _adapter_for(url).read(url)


def company_board_url(url: str) -> str:
    """The company page (its list of open positions) for a posting or company link."""
    return _adapter_for(url).board_url(url)
