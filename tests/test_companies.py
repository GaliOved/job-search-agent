"""Tests for the company lists and the scan. No network: HTTP is faked (see conftest.py)."""

import json

import pytest

from job_agent import companies, config, database
from job_agent.companies import Company, CompanyListError, greenhouse_guesses
from job_agent.job_boards import PositionSummary
from job_agent.tools import execute_tool

GH_API = "https://boards-api.greenhouse.io/v1/boards"
COMEET_BOARD = "https://www.comeet.com/jobs/example/AA.001"
COMEET_POSTING = COMEET_BOARD + "/backend-developer/BB.002"


def gh_jobs(company, *jobs):
    """A Greenhouse board API answer. Each job: (title, location)."""
    return json.dumps({"jobs": [
        {"title": title, "company_name": company, "location": {"name": location},
         "updated_at": "2026-12-18T10:00:00-05:00",
         "absolute_url": f"https://job-boards.greenhouse.io/x/jobs/{number}"}
        for number, (title, location) in enumerate(jobs)
    ]})


def comeet_company_page(*positions):
    """A Comeet company page. Each position: (title, city, country code, experience level)."""
    items = [
        {"name": title, "location": {"name": city, "country": country}, "experience_level": level,
         "time_updated": "2026-12-19", "url_comeet_hosted_page": f"{COMEET_BOARD}/p/{number}"}
        for number, (title, city, country, level) in enumerate(positions)
    ]
    return (
        "<script>var COMPANY_DATA = {\"name\": \"Example Ltd\"};\n"
        "var POSITION_DATA = null;\n"
        f"var COMPANY_POSITIONS_DATA = {json.dumps(items)};</script>"
    )


@pytest.fixture
def lists(tmp_path, monkeypatch):
    """Empty default and user lists in a temporary folder."""
    default_path = tmp_path / "default_companies.json"
    default_path.write_text("[]")
    monkeypatch.setattr(companies, "DEFAULT_COMPANIES_PATH", default_path)

    def set_default(*items):
        default_path.write_text(json.dumps([vars(item) for item in items]))

    return set_default


# --- Finding a board by name ---------------------------------------------------


def test_greenhouse_guesses():
    assert greenhouse_guesses("Cato Networks Ltd") == ["catonetworks", "cato-networks", "catonetworksltd"]
    assert greenhouse_guesses("Similarweb") == ["similarweb"]
    assert greenhouse_guesses("וויקס") == []  # a Hebrew name cannot be guessed: search instead


def test_find_company_by_guessing_the_greenhouse_board(web, lists):
    web.pages[f"{GH_API}/catonetworks/jobs"] = (200, gh_jobs(
        "Cato Networks", ("Junior Developer", "Tel Aviv"), ("Sales", "Chicago, IL")
    ))

    outcome = execute_tool("find_company", {"name": "Cato Networks"})

    assert not outcome.is_error
    assert "Found: Cato Networks (Greenhouse)" in outcome.content
    assert "Open positions in Israel: 1 (of 2 in all)" in outcome.content
    assert "Technical positions among them: 1, of them entry level: 1" in outcome.content
    assert "confirm" in outcome.content


def test_find_company_tells_claude_to_search_when_the_guess_fails(web, lists):
    outcome = execute_tool("find_company", {"name": "Unknown Startup"})
    assert "web_search" in outcome.content
    assert all("greenhouse" in url for url in web.calls)  # only the free guesses were tried


def test_find_company_from_a_comeet_posting_link_reads_the_company_page(web, lists):
    web.pages[COMEET_BOARD] = (200, comeet_company_page(("Student QA", "Haifa", "IL", "Intern")))

    outcome = execute_tool("find_company", {"name": "Example", "url": COMEET_POSTING})

    assert "Found: Example Ltd (Comeet)" in outcome.content
    assert f"Job board: {COMEET_BOARD}" in outcome.content


# --- Changing the user's list -------------------------------------------------------


def test_add_company_saves_the_name_from_the_job_board(web, lists):
    web.pages[COMEET_BOARD] = (200, comeet_company_page())

    outcome = execute_tool("add_company", {"board_url": COMEET_POSTING})

    assert "Added Example Ltd" in outcome.content
    assert companies.user_companies() == [Company("Example Ltd", "Comeet", COMEET_BOARD)]


def test_add_company_twice_keeps_one(web, lists):
    web.pages[COMEET_BOARD] = (200, comeet_company_page())
    execute_tool("add_company", {"board_url": COMEET_BOARD})

    outcome = execute_tool("add_company", {"board_url": COMEET_BOARD})

    assert "already on the company list" in outcome.content
    assert len(companies.user_companies()) == 1


def test_add_company_refuses_other_sites(web, lists):
    outcome = execute_tool("add_company", {"board_url": "https://www.linkedin.com/company/x"})
    assert outcome.is_error
    assert web.calls == []


def test_remove_company(web, lists):
    web.pages[COMEET_BOARD] = (200, comeet_company_page())
    execute_tool("add_company", {"board_url": COMEET_BOARD})

    outcome = execute_tool("remove_company", {"name": "example ltd"})

    assert "Removed Example Ltd" in outcome.content
    assert companies.user_companies() == []


def test_default_companies_cannot_be_removed_from_the_chat(lists):
    lists(Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"))
    with pytest.raises(CompanyListError, match="default list"):
        companies.remove("Similarweb")


def test_damaged_default_list_is_a_clear_error(lists, tmp_path):
    (tmp_path / "default_companies.json").write_text("not json")
    outcome = execute_tool("list_companies", {})
    assert outcome.is_error
    assert "damaged" in outcome.content


def test_the_old_company_file_moves_into_the_database_once(lists):
    old = config.OLD_USER_COMPANIES_PATH
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text(json.dumps([{"name": "Example Ltd", "source": "Comeet", "board_url": COMEET_BOARD}]))

    assert companies.user_companies() == [Company("Example Ltd", "Comeet", COMEET_BOARD)]
    assert not old.exists()
    assert old.with_name("companies.json.bak").exists()  # the old file is kept, renamed
    assert len(companies.user_companies()) == 1  # moved once, not again


def test_a_damaged_old_company_file_is_left_alone(lists):
    old = config.OLD_USER_COMPANIES_PATH
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("not json")

    assert companies.user_companies() == []
    assert old.exists()


# --- The scan --------------------------------------------------------------------


def position(title, level=""):
    return PositionSummary(title, "Tel Aviv", level, "", "", True)


@pytest.mark.parametrize(
    "title",
    [
        "Junior C# Software Developer", "Embedded Infrastructure Engineer", "DBA",
        "Junior Business Data Analyst", "Machine Learning Developer", "SOC Analyst",
        "QA Automation Engineer", "DevOps Engineer", "Head of Data & AI", "C++ Developer",
        "Student Verification Engineer", "Cyber Security Researcher", "מפתחת תוכנה",
    ],
)
def test_technical_positions(title):
    assert companies.is_technical(position(title))


@pytest.mark.parametrize(
    "title",
    [
        "Subsidiaries Assistant Controller", "Junior Sales Manager", "Sales Engineer",
        "Office & Welfare Admin (Student / Temp)", "Fraud Analyst - Student position",
        "Debug Technician", "Junior Hardware Engineer", "Account Executive",
        "Talent Acquisition Specialist", "Product Marketing Manager", "Product Designer",
    ],
)
def test_non_technical_positions(title):
    assert not companies.is_technical(position(title))


@pytest.mark.parametrize(
    ("title", "experience_level", "level"),
    [
        ("Junior Backend Developer", "", "entry"),
        ("QA Engineer", "Entry-level", "entry"),  # from the board's experience level
        ("Senior Data Engineer", "", "senior"),
        ("Backend Team Lead", "", "senior"),
        ("Backend Developer", "Mid-level", "mid"),
        ("Internal Tools Developer", "", "mid"),  # "Internal" is not "intern"
        ("Senior Infrastructure Engineer", "Junior-Mid", "senior"),  # the title decides
    ],
)
def test_levels(title, experience_level, level):
    for each in companies.LEVELS:
        expected = each in ("any", level)
        assert companies.level_fits(position(title, experience_level), each) is expected


@pytest.mark.parametrize("title, words, expected", [
    ("Senior Back-End Engineer", ["backend"], True),  # missed in a real run before this fix
    ("Senior Backend Engineer", ["back-end"], True),
    ("Full-Stack Developer", ["fullstack"], True),
    ("AI-Security Researcher", ["security"], True),  # the hyphen still separates words too
    ("Senior Backend Engineer", ["frontend"], False),
])
def test_title_words_ignore_hyphens(title, words, expected):
    assert companies.fits(position(title), title_words=words) is expected


def test_scan_keeps_technical_positions_in_israel_from_both_lists(web, lists):
    lists(Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_jobs(
        "Similarweb",
        ("Junior Data Analyst", "Tel Aviv"),
        ("Senior Backend Engineer", "Tel Aviv"),
        ("Data Engineer", "London"),  # not in Israel
        ("Account Executive", "Tel Aviv"),  # not technical
    ))
    web.pages[COMEET_BOARD] = (200, comeet_company_page(
        ("QA Engineer", "Haifa", "IL", "Entry-level"),
        ("Sales Manager", "Haifa", "IL", "Senior"),
    ))
    execute_tool("add_company", {"board_url": COMEET_BOARD})

    text = execute_tool("scan_companies", {}).content

    assert "Scanned the job boards of 2 companies" in text
    assert "(level: any)" in text
    assert "Found 3" in text
    assert "Similarweb | Junior Data Analyst | Tel Aviv" in text
    assert "Similarweb | Senior Backend Engineer | Tel Aviv" in text
    assert "Example Ltd | QA Engineer | Haifa" in text
    for left_out in ("London", "Account Executive", "Sales Manager"):
        assert left_out not in text


def test_scan_at_one_level(web, lists):
    lists(Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_jobs(
        "Similarweb", ("Junior Data Analyst", "Tel Aviv"), ("Senior Backend Engineer", "Tel Aviv")
    ))

    text = execute_tool("scan_companies", {"level": "senior"}).content

    assert "Senior Backend Engineer" in text
    assert "Junior Data Analyst" not in text


def test_scan_with_other_title_words(web, lists):
    lists(Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_jobs(
        "Similarweb", ("QA Automation Engineer", "Tel Aviv"), ("Junior Developer", "Tel Aviv")
    ))

    text = execute_tool("scan_companies", {"title_words": ["QA"]}).content

    # A short list is shown in full: the title words only put matches first.
    assert text.index("QA Automation Engineer") < text.index("Other technical positions")
    assert text.index("Other technical positions") < text.index("Junior Developer")


SIMILARWEB_JOBS = (
    ("Junior Python Developer", "Tel Aviv"),
    ("Junior Backend Engineer", "Tel Aviv"),  # may need Python too, but does not say so
    ("Junior Data Analyst", "Tel Aviv"),
    ("Senior Python Developer", "Tel Aviv"),  # another level: never listed
)


def test_short_scan_lists_positions_without_the_title_words_too(web, lists):
    lists(Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_jobs("Similarweb", *SIMILARWEB_JOBS))

    text = execute_tool("scan_companies", {"level": "entry", "title_words": ["python"]}).content

    assert "Found 1 with the title words" in text
    assert "Other technical positions at this level (2)" in text
    for title in ("Junior Python Developer", "Junior Backend Engineer", "Junior Data Analyst"):
        assert title in text
    assert "Senior Python Developer" not in text


def test_long_scan_only_tells_how_many_the_title_words_left_out(web, lists, monkeypatch):
    monkeypatch.setattr(config, "SCAN_MAX_LISTED", 2)
    lists(Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_jobs("Similarweb", *SIMILARWEB_JOBS))

    text = execute_tool("scan_companies", {"level": "entry", "title_words": ["python"]}).content

    assert "Junior Python Developer" in text
    assert "Junior Backend Engineer" not in text
    assert "Note: 2 other technical positions at this level" in text


def test_scan_says_its_positions_are_open_whatever_their_date(web, lists):
    lists(Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_jobs("Similarweb", ("Data Engineer", "Tel Aviv")))
    assert "open now, whatever their date" in execute_tool("scan_companies", {}).content


def test_scan_without_title_words_has_no_note(web, lists):
    lists(Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_jobs("Similarweb", ("Data Engineer", "Tel Aviv")))
    assert "Note:" not in execute_tool("scan_companies", {}).content


def test_scan_reports_boards_it_could_not_read_and_goes_on(web, lists):
    lists(
        Company("Gone", "Greenhouse", "https://job-boards.greenhouse.io/gone"),
        Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb"),
    )
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_jobs("Similarweb", ("Student Data Analyst", "Tel Aviv")))

    text = execute_tool("scan_companies", {}).content

    assert "Student Data Analyst" in text
    assert "Could not read: Gone" in text


def test_scan_with_no_companies(lists):
    assert "no companies on the lists yet" in execute_tool("scan_companies", {}).content


@pytest.mark.parametrize("bad", ["junior", [], [""], ["x"] * 21])
def test_scan_rejects_bad_title_words(lists, bad):
    assert execute_tool("scan_companies", {"title_words": bad}).is_error


def test_scan_rejects_an_unknown_level(lists):
    assert execute_tool("scan_companies", {"level": "expert"}).is_error


# --- New positions and saved jobs in the scan -----------------------------------

SIMILARWEB = Company("Similarweb", "Greenhouse", "https://job-boards.greenhouse.io/similarweb")


def gh_board(*titles):
    """A Greenhouse board in Tel Aviv, with a different link for each title."""
    return json.dumps({"jobs": [
        {"id": 100 + number, "title": title, "location": {"name": "Tel Aviv"},
         "updated_at": "2026-12-18T10:00:00-05:00"}
        for number, title in enumerate(titles)
    ]})


def gh_link(number):
    return f"https://job-boards.greenhouse.io/similarweb/jobs/{100 + number}"


def test_the_first_scan_marks_nothing_new(web, lists):
    lists(SIMILARWEB)
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Data Engineer"))

    text = execute_tool("scan_companies", {}).content

    assert "NEW" not in text


def test_a_later_scan_marks_positions_no_earlier_scan_saw(web, lists):
    lists(SIMILARWEB)
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Data Engineer"))
    execute_tool("scan_companies", {})
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Data Engineer", "QA Engineer"))

    text = execute_tool("scan_companies", {}).content

    assert f"QA Engineer | Tel Aviv | updated 2026-12-18 | {gh_link(1)} | NEW" in text
    assert f"{gh_link(0)} | NEW" not in text
    assert "NEW: no earlier scan saw it" in text


def test_a_scan_at_one_level_remembers_every_level(web, lists):
    lists(SIMILARWEB)
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Junior Developer", "Senior Developer"))
    execute_tool("scan_companies", {"level": "entry"})
    execute_tool("scan_companies", {"level": "entry"})

    text = execute_tool("scan_companies", {"level": "senior"}).content

    assert "Senior Developer" in text
    assert "NEW" not in text  # the entry-level scan already saw it


def test_only_new_positions(web, lists):
    lists(SIMILARWEB)
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Data Engineer"))
    execute_tool("scan_companies", {})
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Data Engineer", "QA Engineer"))

    text = execute_tool("scan_companies", {"only_new": True}).content

    assert "only new positions" in text
    assert "QA Engineer" in text
    assert "Data Engineer" not in text


def test_only_new_on_the_first_scan_explains_why_there_are_none(web, lists):
    lists(SIMILARWEB)
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Data Engineer"))

    text = execute_tool("scan_companies", {"only_new": True}).content

    assert "This is the first scan" in text
    assert "Found 0" in text


def test_scan_marks_saved_jobs_by_link_and_by_name(web, lists):
    lists(SIMILARWEB)
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Data Engineer", "QA Engineer", "DevOps Engineer"))
    database.save_job("Data Engineer", "Similarweb", url=gh_link(0), status="applied")
    database.save_job("qa  engineer", "similarweb")  # saved by name only, without the link

    text = execute_tool("scan_companies", {}).content

    assert f"{gh_link(0)} | saved: applied" in text
    assert f"{gh_link(1)} | saved: interesting" in text
    assert f"{gh_link(2)} | saved" not in text


def test_scan_rejects_a_bad_only_new(lists):
    assert execute_tool("scan_companies", {"only_new": "yes"}).is_error


def test_the_default_list_in_the_repository_is_valid():
    for company in companies.default_companies():
        assert company.source in ("Comeet", "Greenhouse")
        assert company.board_url.startswith("https://")
