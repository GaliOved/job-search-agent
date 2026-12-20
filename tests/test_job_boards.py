"""Tests for the job-board reader. No network: every HTTP request is faked."""

import io
import json
import urllib.error

import pytest

from job_agent import config, job_boards
from job_agent.job_boards import JobBoardError, html_to_text, in_job_country, read_posting
from job_agent.tools import execute_tool

COMEET_URL = "https://www.comeet.com/jobs/example/AA.001/junior-backend-developer/BB.002"
COMEET_COMPANY_URL = "https://www.comeet.com/jobs/example/AA.001"
COMEET_ROBOTS = "https://www.comeet.com/robots.txt"
GREENHOUSE_URL = "https://job-boards.greenhouse.io/example/jobs/123"
GREENHOUSE_API = "https://boards-api.greenhouse.io/v1/boards/example/jobs/123"

OPEN_POSITION = {
    "name": "Junior Backend Developer",
    "company_name": "Example Ltd",
    "location": {"name": "Israel: Tel Aviv", "country": "IL"},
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


COMPANY_POSITIONS = [
    {"name": "Sales Manager", "location": {"name": "Chicago, IL", "country": "US"},
     "time_updated": "2026-12-19", "url_comeet_hosted_page": "https://x/1"},
    {"name": "Junior QA", "location": {"name": "Haifa", "country": "IL"},
     "experience_level": "Entry-level", "time_updated": "2026-12-10",
     "url_comeet_hosted_page": "https://x/2"},
    {"name": "Student Developer", "location": {"name": "Herzliya, Israel", "country": ""},
     "time_updated": "2026-12-18", "url_comeet_hosted_page": "https://x/3"},
]


def comeet_page(position, positions=()):
    """A page shaped like a real Comeet page: the job data sits in JavaScript variables.

    positions=None leaves COMPANY_POSITIONS_DATA null, as on an open posting's page.
    """
    positions_json = "null" if positions is None else json.dumps(list(positions))
    return (
        "<html><head><script>\n"
        f"var COMPANY_DATA = {json.dumps({'name': 'Example Ltd'})};\n"
        f"var POSITION_DATA = {json.dumps(position)};\n"
        f"var COMPANY_POSITIONS_DATA = {positions_json};\n"
        "</script></head><body><div id='app'></div></body></html>"
    )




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


def test_comeet_company_page_lists_only_positions_in_israel_newest_first(web):
    web.pages[COMEET_COMPANY_URL] = (200, comeet_page(None, COMPANY_POSITIONS))

    result = read_posting(COMEET_COMPANY_URL)

    text = result.to_text()
    assert "Sales Manager" not in text
    assert "(1 position outside Israel was left out.)" in text
    assert text.index("Student Developer") < text.index("Junior QA")  # updated later


def test_comeet_closed_posting_lists_the_companys_open_positions(web):
    # A closed posting's page already holds the company's open positions.
    web.pages[COMEET_URL] = (200, comeet_page(None, COMPANY_POSITIONS))

    posting = read_posting(COMEET_URL)

    text = posting.to_text()
    assert "Status: CLOSED" in text
    assert "Other open positions at this company in Israel:" in text
    assert "Junior QA | Haifa | Entry-level" in text
    assert "Sales Manager" not in text
    assert web.calls.count(COMEET_URL) == 1  # no extra request was needed


def test_comeet_closed_posting_reads_the_company_page_if_needed(web):
    web.pages[COMEET_URL] = (200, comeet_page(None, positions=None))
    web.pages[COMEET_COMPANY_URL] = (200, comeet_page(None, COMPANY_POSITIONS))

    posting = read_posting(COMEET_URL)

    assert "Junior QA" in posting.to_text()
    assert COMEET_COMPANY_URL in web.calls


def test_closed_posting_still_reported_if_the_company_list_fails(web):
    web.pages[COMEET_URL] = (200, comeet_page(None, positions=None))
    web.pages[COMEET_COMPANY_URL] = (500, "")

    posting = read_posting(COMEET_URL)

    assert not posting.is_open
    assert posting.company_positions is None


def test_comeet_open_posting_outside_israel_comes_back_without_its_text(web):
    abroad = {**OPEN_POSITION, "location": {"name": "Berlin, Germany", "country": "DE"}}
    web.pages[COMEET_URL] = (200, comeet_page(abroad))

    text = read_posting(COMEET_URL).to_text()

    assert "Status: OUTSIDE ISRAEL" in text
    assert "Build APIs" not in text  # no tokens spent on a job she does not want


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


def test_greenhouse_positions_get_their_greenhouse_link(web):
    # Riskified sets absolute_url to its own careers site, which the reader cannot read.
    jobs = {"jobs": [{"id": 8653104002, "title": "Junior Data Scientist", "location": {"name": "Tel Aviv"},
                      "absolute_url": "https://www.example.com/careers/job/?gh_jid=8653104002"}]}
    web.pages["https://boards-api.greenhouse.io/v1/boards/example/jobs"] = (200, json.dumps(jobs))

    result = read_posting("https://job-boards.greenhouse.io/example")

    url = result.positions[0].url
    assert url == "https://job-boards.greenhouse.io/example/jobs/8653104002"
    assert read_posting(url).source == "Greenhouse"  # the reader accepts it (closed here: no API page)


def test_greenhouse_closed_posting(web):
    # The API answers 404 for a posting that has closed (the default of the fake),
    # and here the company's board is gone too.
    posting = read_posting(GREENHOUSE_URL)
    assert not posting.is_open
    assert posting.company_positions is None


def test_greenhouse_closed_posting_lists_the_companys_open_positions(web):
    jobs = {"jobs": [
        {"title": "Junior Data Analyst", "company_name": "Example Ltd", "location": {"name": "Tel Aviv"},
         "absolute_url": "https://job-boards.greenhouse.io/example/jobs/2"},
        {"title": "Account Executive", "company_name": "Example Ltd", "location": {"name": "London"},
         "absolute_url": "https://job-boards.greenhouse.io/example/jobs/3"},
    ]}
    web.pages["https://boards-api.greenhouse.io/v1/boards/example/jobs"] = (200, json.dumps(jobs))

    posting = read_posting(GREENHOUSE_URL)

    text = posting.to_text()
    assert "Company: Example Ltd" in text  # the real name, from the board
    assert "Junior Data Analyst | Tel Aviv" in text
    assert "Account Executive" not in text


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


def test_http_get_treats_a_redirect_to_the_home_page_as_not_found(monkeypatch):
    # Comeet sends the page of a company that left it to its home page.
    monkeypatch.setattr(
        job_boards.urllib.request, "urlopen",
        lambda request, timeout: FakeResponse(b"<html>home</html>", "https://www.comeet.com/"),
    )
    assert job_boards._http_get(COMEET_COMPANY_URL) == (404, "")


def test_comeet_company_page_that_is_gone_is_a_clear_error(web):
    with pytest.raises(JobBoardError, match="no job board on Comeet"):
        read_posting(COMEET_COMPANY_URL)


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


# --- The country filter -------------------------------------------------------


@pytest.mark.parametrize(
    ("location", "country_code", "expected"),
    [
        ("Tel Aviv", "", True),
        ("Herzliya, Tel Aviv District, Israel", "", True),
        ("Kfar Saba, Israel", "IL", True),
        ("Remote", "IL", True),
        ("תל אביב", "", True),
        ("Chicago, IL", "", False),  # IL here is Illinois
        ("Lodz, Poland", "", False),  # "Lod" only as a whole word
        ("Mexico", "MX", False),
        ("", "", None),  # unknown: kept, so nothing is lost by mistake
    ],
)
def test_in_job_country(location, country_code, expected):
    assert in_job_country(location, country_code) is expected


def test_no_job_country_means_any_country(monkeypatch):
    monkeypatch.setattr(config, "JOB_COUNTRY", None)
    assert in_job_country("Berlin, Germany") is True
