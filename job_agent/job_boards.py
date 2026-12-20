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
open positions instead.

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


class JobBoardError(Exception):
    """A posting could not be read. The message is shown to Claude."""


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

    def summary(self) -> str:
        if not self.is_open:
            return f"{self.source} posting: closed ({self.url})"
        return f"{self.source} posting: {self.title} at {self.company} (open)"

    def to_text(self) -> str:
        lines = [f"Source: {self.source}"]
        if not self.is_open:
            lines.append("Status: CLOSED - this posting is no longer open.")
            if self.company:
                lines.append(f"Company: {self.company}")
            lines.append(f"Link: {self.url}")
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


@dataclass
class CompanyPositions:
    """A company's list of open positions (from a company page link)."""

    source: str
    company: str
    url: str
    positions: list[PositionSummary]

    def summary(self) -> str:
        return f"{self.source} company page: {self.company}, {len(self.positions)} open positions"

    def to_text(self) -> str:
        # Positions in the home country first; the rest keep their order.
        positions = sorted(
            self.positions, key=lambda p: config.HOME_COUNTRY.lower() not in p.location.lower()
        )
        limit = config.JOB_BOARD_MAX_LISTED_POSITIONS
        lines = [
            f"Source: {self.source}",
            f"Company page: {self.company} - {len(positions)} open positions",
            f"Link: {self.url}",
            "",
        ]
        for position in positions[:limit]:
            details = [position.location, position.experience_level, position.updated and f"updated {position.updated}"]
            lines.append(" | ".join([position.title, *[d for d in details if d], position.url]))
        if len(positions) > limit:
            lines.append(f"... and {len(positions) - limit} more")
        return "\n".join(lines)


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
            if urlsplit(response.geturl()).netloc != host:
                raise JobBoardError(f"{host} redirected to another site, so the page was not read.")
            body = response.read(config.JOB_BOARD_MAX_PAGE_BYTES + 1)
            status = response.status
    except urllib.error.HTTPError as error:  # 404, 500... - the caller decides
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


def read_comeet(url: str) -> ReadResult:
    """Comeet: /jobs/<company>/<company id> is a company page, plus /<slug>/<position id> a posting."""
    path = [part for part in urlsplit(url).path.split("/") if part]
    if len(path) < 3 or path[0] != "jobs":
        raise JobBoardError("This Comeet link is not a job posting or a company page.")
    page = _get(url)
    if page is None:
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
            return JobPosting("Comeet", url, is_open=False, company=company)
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
        )

    positions = _embedded_json(page, "COMPANY_POSITIONS_DATA") or []
    return CompanyPositions(
        source="Comeet",
        company=company,
        url=url,
        positions=[
            PositionSummary(
                title=item.get("name") or "",
                location=_comeet_location(item),
                experience_level=item.get("experience_level") or "",
                updated=(item.get("time_updated") or "")[:10],
                url=item.get("url_comeet_hosted_page") or "",
            )
            for item in positions
        ],
    )


# --- Adapter: Greenhouse ----------------------------------------------------

GREENHOUSE_API = "https://boards-api.greenhouse.io/v1/boards"


def read_greenhouse(url: str) -> ReadResult:
    """Greenhouse: /<board> is a company page, /<board>/jobs/<id> a posting. Read via the public API."""
    match = re.fullmatch(r"/([\w.-]+)(?:/jobs/(\d+))?/?", urlsplit(url).path)
    if match is None:
        raise JobBoardError("This Greenhouse link is not a job posting or a company job board.")
    board, job_id = match.groups()

    if job_id:  # one posting
        body = _get(f"{GREENHOUSE_API}/{board}/jobs/{job_id}")
        if body is None:  # the API answers 404 for a closed posting
            return JobPosting("Greenhouse", url, is_open=False, company=board)
        job = json.loads(body)
        return JobPosting(
            source="Greenhouse",
            url=url,
            is_open=True,
            title=job.get("title") or "",
            company=job.get("company_name") or board,
            location=(job.get("location") or {}).get("name") or "",
            updated=(job.get("updated_at") or "")[:10],
            # The API sends the HTML escaped (&lt;p&gt;), so unescape it first.
            sections=[("Description", html_to_text(html.unescape(job.get("content") or "")))],
        )

    body = _get(f"{GREENHOUSE_API}/{board}/jobs")
    if body is None:
        raise JobBoardError(f"There is no Greenhouse job board named '{board}'.")
    jobs = json.loads(body).get("jobs") or []
    return CompanyPositions(
        source="Greenhouse",
        company=(jobs[0].get("company_name") if jobs else None) or board,
        url=url,
        positions=[
            PositionSummary(
                title=job.get("title") or "",
                location=(job.get("location") or {}).get("name") or "",
                experience_level="",
                updated=(job.get("updated_at") or "")[:10],
                url=job.get("absolute_url") or "",
            )
            for job in jobs
        ],
    )


# --- The key ring -----------------------------------------------------------


class Adapter(NamedTuple):
    name: str
    hosts: frozenset[str]
    read: Callable[[str], ReadResult]


ADAPTERS = [
    Adapter("Comeet", frozenset({"www.comeet.com", "comeet.com"}), read_comeet),
    Adapter("Greenhouse", frozenset({"job-boards.greenhouse.io", "boards.greenhouse.io"}), read_greenhouse),
]


def supported_sites() -> str:
    return " and ".join(adapter.name for adapter in ADAPTERS)


def read_posting(url: str) -> ReadResult:
    """Read a posting or a company page from a supported job board."""
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise JobBoardError("The link must start with https://.")
    host = parts.netloc.lower()
    for adapter in ADAPTERS:
        if host in adapter.hosts:
            return adapter.read(url)
    raise JobBoardError(
        f"This tool reads only {supported_sites()} links. For other sites, use web_fetch "
        "or ask the user to paste the job text."
    )
