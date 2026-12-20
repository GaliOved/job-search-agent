"""Tests for the job-board reader. No network: every HTTP request is faked."""

import io
import json
import urllib.error
from types import SimpleNamespace

import pytest

from job_agent import job_boards
from job_agent.job_boards import JobBoardError, html_to_text, read_posting
from job_agent.tools import execute_tool

COMEET_URL = "https://www.comeet.com/jobs/example/AA.001/junior-backend-developer/BB.002"
COMEET_COMPANY_URL = "https://www.comeet.com/jobs/example/AA.001"
COMEET_ROBOTS = "https://www.comeet.com/robots.txt"
GREENHOUSE_URL = "https://job-boards.greenhouse.io/example/jobs/123"
GREENHOUSE_API = "https://boards-api.greenhouse.io/v1/boards/example/jobs/123"

OPEN_POSITION = {
    "name": "Junior Backend Developer",
    "company_name": "Example Ltd",
    "location": {"name": "Israel: Tel Aviv"},
    "workplace_type": "Hybrid",
    "experience_level": "Entry-level",
    "time_updated": "2026-12-18T10:00:00Z",
    "custom_fields": {
        "details": [
            {"name": "Description", "value": "<p>Build APIs &amp; services.</p>"},
            {"name": "Requirements", "value": "<ul><li><p>Python</p></li><li>SQL</li></ul>"},
            {"name": "The top candidate will also have", "value": ""},
        ]
    },
}


def comeet_page(position, positions=()):
    """A page shaped like a real Comeet page: the job data sits in JavaScript variables."""
    return (
        "<html><head><script>\n"
        f"var COMPANY_DATA = {json.dumps({'name': 'Example Ltd'})};\n"
        f"var POSITION_DATA = {json.dumps(position)};\n"
        f"var COMPANY_POSITIONS_DATA = {json.dumps(list(positions))};\n"
        "</script></head><body><div id='app'></div></body></html>"
    )


@pytest.fixture
def web(monkeypatch):
    """Fake internet: `web.pages[url] = (status, body)`. Unknown URLs answer 404."""
    pages, calls = {}, []

    def fake_http_get(url):
        calls.append(url)
        answer = pages.get(url, (404, ""))
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(job_boards, "_http_get", fake_http_get)
    monkeypatch.setattr(job_boards, "_robots_cache", {})
    return SimpleNamespace(pages=pages, calls=calls)


# --- Comeet ------------------------------------------------------------------


def test_comeet_open_posting(web):
    web.pages[COMEET_URL] = (200, comeet_page(OPEN_POSITION))

    posting = read_posting(COMEET_URL)

    assert posting.is_open
    assert posting.title == "Junior Backend Developer"
    assert posting.location == "Israel: Tel Aviv (Hybrid)"
    assert posting.updated == "2026-12-18"
    text = posting.to_text()
    assert "Status: OPEN" in text
    assert "Build APIs & services." in text
    assert "Requirements:\n- Python\n- SQL" in text
    assert "top candidate" not in text  # empty sections are left out


def test_comeet_closed_posting(web):
    # Comeet keeps the page of a closed posting, but POSITION_DATA is null.
    web.pages[COMEET_URL] = (200, comeet_page(None))

    posting = read_posting(COMEET_URL)

    assert not posting.is_open
    assert "Status: CLOSED" in posting.to_text()


def test_comeet_company_page_lists_open_positions_home_country_first(web):
    positions = [
        {"name": "Sales Manager", "location": {"name": "Chicago"}, "url_comeet_hosted_page": "https://x/1"},
        {"name": "Junior QA", "location": {"name": "Israel: Haifa"}, "experience_level": "Entry-level",
         "url_comeet_hosted_page": "https://x/2"},
    ]
    web.pages[COMEET_COMPANY_URL] = (200, comeet_page(None, positions))

    result = read_posting(COMEET_COMPANY_URL)

    assert len(result.positions) == 2
    text = result.to_text()
    assert "2 open positions" in text
    assert text.index("Junior QA") < text.index("Sales Manager")


def test_comeet_layout_change_is_a_clear_error(web):
    web.pages[COMEET_URL] = (200, "<html><body>A new page design</body></html>")
    with pytest.raises(JobBoardError, match="layout has changed"):
        read_posting(COMEET_URL)


# --- Greenhouse --------------------------------------------------------------


def test_greenhouse_open_posting_uses_the_public_api(web):
    job = {
        "title": "Junior Python Developer",
        "company_name": "Example Ltd",
        "location": {"name": "Tel Aviv, Israel"},
        "updated_at": "2026-12-15T08:28:51-05:00",
        "content": "&lt;h2&gt;About&lt;/h2&gt;&lt;p&gt;Python &amp;amp; SQL&lt;/p&gt;",  # escaped HTML
    }
    web.pages[GREENHOUSE_API] = (200, json.dumps(job))

    posting = read_posting(GREENHOUSE_URL)

    assert posting.is_open
    assert posting.title == "Junior Python Developer"
    assert "About\nPython & SQL" in posting.to_text()
    assert GREENHOUSE_URL not in web.calls  # the page itself is not read, only the API


def test_greenhouse_closed_posting(web):
    # The API answers 404 for a posting that has closed (the default of the fake).
    posting = read_posting(GREENHOUSE_URL)
    assert not posting.is_open


def test_greenhouse_board_lists_open_positions(web):
    jobs = {"jobs": [{"title": "AI Engineer", "location": {"name": "Tel Aviv, Israel"},
                      "absolute_url": "https://job-boards.greenhouse.io/example/jobs/1"}]}
    web.pages["https://boards-api.greenhouse.io/v1/boards/example/jobs"] = (200, json.dumps(jobs))

    result = read_posting("https://job-boards.greenhouse.io/example")

    assert [position.title for position in result.positions] == ["AI Engineer"]


# --- Rules: robots.txt, supported sites, errors --------------------------------


def test_robots_txt_that_forbids_the_page_stops_the_read(web):
    web.pages[COMEET_ROBOTS] = (200, "User-agent: *\nDisallow: /jobs/\n")
    web.pages[COMEET_URL] = (200, comeet_page(OPEN_POSITION))

    with pytest.raises(JobBoardError, match="robots.txt"):
        read_posting(COMEET_URL)
    assert COMEET_URL not in web.calls  # the page was never requested


def test_robots_txt_is_read_once_per_site(web):
    web.pages[COMEET_ROBOTS] = (200, "User-agent: *\nDisallow: /wp-admin/\n")
    web.pages[COMEET_URL] = (200, comeet_page(OPEN_POSITION))

    read_posting(COMEET_URL)
    read_posting(COMEET_URL)

    assert web.calls.count(COMEET_ROBOTS) == 1


@pytest.mark.parametrize(
    "url", ["https://www.linkedin.com/jobs/view/123", "https://evil.example/?cv=secret"]
)
def test_other_sites_are_refused_without_any_request(web, url):
    with pytest.raises(JobBoardError, match="web_fetch"):
        read_posting(url)
    assert web.calls == []


def test_plain_http_is_refused(web):
    with pytest.raises(JobBoardError, match="https"):
        read_posting(COMEET_URL.replace("https", "http"))


def test_server_error_is_a_clear_error(web):
    web.pages[COMEET_URL] = (500, "")
    with pytest.raises(JobBoardError, match="HTTP 500"):
        read_posting(COMEET_URL)


def test_tool_turns_errors_into_error_results(web):
    web.pages[COMEET_URL] = JobBoardError("Could not reach www.comeet.com: timed out")
    outcome = execute_tool("read_job_posting", {"url": COMEET_URL})
    assert outcome.is_error
    assert "timed out" in outcome.content


def test_tool_returns_the_posting_text(web):
    web.pages[COMEET_URL] = (200, comeet_page(OPEN_POSITION))
    outcome = execute_tool("read_job_posting", {"url": COMEET_URL})
    assert not outcome.is_error
    assert outcome.content.startswith("Source: Comeet\nStatus: OPEN")


# --- The real HTTP function (urlopen faked) -------------------------------------


class FakeResponse(io.BytesIO):
    def __init__(self, body, url, status=200):
        super().__init__(body)
        self.status, self._url = status, url

    def geturl(self):
        return self._url


def test_http_get_refuses_a_redirect_to_another_site(monkeypatch):
    monkeypatch.setattr(
        job_boards.urllib.request, "urlopen",
        lambda request, timeout: FakeResponse(b"hi", "https://other.example/page"),
    )
    with pytest.raises(JobBoardError, match="redirected"):
        job_boards._http_get(COMEET_URL)


def test_http_get_returns_the_status_of_http_errors(monkeypatch):
    def not_found(request, timeout):
        raise urllib.error.HTTPError(COMEET_URL, 404, "Not Found", None, None)

    monkeypatch.setattr(job_boards.urllib.request, "urlopen", not_found)
    assert job_boards._http_get(COMEET_URL) == (404, "")


# --- HTML to text ----------------------------------------------------------------


def test_html_to_text_keeps_paragraphs_and_list_items():
    markup = (
        "<h2>About</h2><p>We build &amp; ship.</p>"
        "<ul><li><p>Python</p></li><li>SQL <b>and</b> Git</li></ul><script>var x = 1;</script>"
    )
    assert html_to_text(markup) == "About\nWe build & ship.\n- Python\n- SQL and Git"


def test_comeet_consent_page_is_not_bypassed(web):
    page = "<html><head><title>Request for consent | Recruiting</title></head><body></body></html>"
    web.pages[COMEET_URL] = (200, page)
    with pytest.raises(JobBoardError, match="consent"):
        read_posting(COMEET_URL)


def test_comeet_page_without_company_data_still_works(web):
    page = comeet_page(OPEN_POSITION).replace("var COMPANY_DATA", "var OTHER_DATA")
    web.pages[COMEET_URL] = (200, page)
    assert read_posting(COMEET_URL).company == "Example Ltd"  # taken from POSITION_DATA
