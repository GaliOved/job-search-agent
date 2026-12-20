"""Tests for the Streamlit app, run without a browser (Streamlit's AppTest).

No API calls: the chat uses a fake run_agent, and HTTP is faked (see conftest.py).
"""

import json
import logging

import anthropic
import httpx2
import pytest
from streamlit.testing.v1 import AppTest

from job_agent import companies, config, database, web
from job_agent.agent import AgentResult

APP = str(config.PROJECT_ROOT / "app.py")
GH_API = "https://boards-api.greenhouse.io/v1/boards"


@pytest.fixture(autouse=True)
def app_setup(monkeypatch, tmp_path):
    """An API key that is never used, an empty default list, and no cached client."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-never-sent")
    default_path = tmp_path / "default_companies.json"
    default_path.write_text("[]")
    monkeypatch.setattr(companies, "DEFAULT_COMPANIES_PATH", default_path)
    web.get_client.clear()
    yield default_path
    web.get_client.clear()


def open_app(page: str | None = None) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    if page:
        app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception
    return app


def fake_agent(text="מצאתי 2 משרות פתוחות.", error=None):
    """A run_agent replacement that logs one step, like the real loop."""
    calls = []

    def run(client, messages, user_input):
        calls.append(user_input)
        logging.getLogger("job_agent.agent").info("Tool call 1/10: scan_companies {}")
        if error:
            raise error
        messages.append({"role": "user", "content": user_input})
        return AgentResult(text=text, api_calls=2, tool_calls=1, cost_usd=0.0012)

    run.calls = calls
    return run


# --- Small helpers ---------------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("מצאתי 3 משרות", True),
    ("**Wiz** - Security Researcher", False),
    ("https://www.comeet.com/jobs/x - משרה פתוחה", True),  # the link does not count
    ("42", False),
])
def test_is_hebrew(text, expected):
    assert web.is_hebrew(text) is expected


def test_costs_are_escaped_for_streamlit():
    assert web.money(0.0123) == "~\\$0.0123"


# --- Chat ---------------------------------------------------------------------------------


def test_the_app_opens_on_the_chat():
    app = open_app()
    assert app.title[0].value == "Chat with the agent"
    assert [radio.value for radio in app.sidebar.radio] == ["Chat"]


def test_chat_shows_the_answer_the_steps_and_the_cost(monkeypatch):
    agent = fake_agent()
    monkeypatch.setattr(web, "run_agent", agent)
    app = open_app()

    app.chat_input[0].set_value("תמצאי לי משרות ג'וניור").run()

    assert agent.calls == ["תמצאי לי משרות ג'וניור"]
    assert len(app.chat_message) == 2
    assert app.chat_message[1].markdown[0].value == "מצאתי 2 משרות פתוחות."
    assert "How the agent worked (1 steps)" in [expander.label for expander in app.expander]
    assert any("scan_companies" in text.value for text in app.text)
    assert any("2 API calls" in caption.value for caption in app.caption)
    assert any("Spent in this session: ~\\$0.0012" in caption.value for caption in app.sidebar.caption)


def test_the_conversation_goes_on_and_can_start_again(monkeypatch):
    monkeypatch.setattr(web, "run_agent", fake_agent())
    app = open_app()
    app.chat_input[0].set_value("first").run()
    app.chat_input[0].set_value("second").run()
    assert len(app.chat_message) == 4
    assert len(app.session_state.messages) == 2

    app.sidebar.button(key="new_conversation").click().run()

    assert len(app.chat_message) == 0
    assert app.session_state.messages == []


def test_an_api_error_is_shown_and_the_chat_goes_on(monkeypatch):
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    monkeypatch.setattr(web, "run_agent", fake_agent(error=error))
    app = open_app()

    app.chat_input[0].set_value("hello").run()

    assert not app.exception
    assert "Could not reach the Claude API" in app.error[0].value


def test_without_an_api_key_the_chat_says_so(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    app = open_app()
    assert "ANTHROPIC_API_KEY is not set" in app.error[0].value
    assert app.chat_input[0].disabled


# --- Job tracker -------------------------------------------------------------------------------


def test_add_a_job_by_hand(web):
    app = open_app("Job tracker")
    app.text_input(key="add_title").input("Backend Developer")
    app.text_input(key="add_company").input("Some Startup")
    app.selectbox(key="add_status").set_value("applied")
    app.text_input(key="add_notes").input("Referred by Dana")

    app.button(key="add_job_submit").click().run()

    assert "Saved job #1" in app.toast[0].value
    job = database.get_job(1)
    assert (job.title, job.company, job.status) == ("Backend Developer", "Some Startup", "applied")
    assert app.dataframe[0].value["Title"].tolist() == ["Backend Developer"]


def test_adding_a_job_without_a_title_is_an_error(web):
    app = open_app("Job tracker")
    app.text_input(key="add_company").input("Some Startup")
    app.button(key="add_job_submit").click().run()
    assert "title must be a non-empty string" in app.error[0].value
    assert database.list_jobs() == []


def test_update_a_status_on_the_page():
    database.save_job("Backend Developer", "Some Startup", status="applied")
    app = open_app("Job tracker")

    app.selectbox(key="new_status").set_value("interview")
    app.text_input(key="status_note").input("Jan 5")
    app.button(key="update_submit").click().run()

    job = database.get_job(1)
    assert job.status == "interview"
    assert job.notes.endswith("Jan 5")
    assert "applied -> interview" in app.toast[0].value


def test_the_tracker_filters_by_status():
    database.save_job("Backend Developer", "Some Startup", status="applied")
    database.save_job("QA Engineer", "Other Ltd")
    app = open_app("Job tracker")

    app.selectbox(key="filter_status").set_value("applied").run()

    assert app.dataframe[0].value["Title"].tolist() == ["Backend Developer"]


def test_an_empty_tracker():
    app = open_app("Job tracker")
    assert "No saved jobs here" in app.info[0].value


# --- Scan ---------------------------------------------------------------------------------------


def gh_board(*titles):
    return json.dumps({"jobs": [
        {"id": 100 + number, "title": title, "location": {"name": "Tel Aviv"},
         "updated_at": "2026-12-18T10:00:00-05:00"}
        for number, title in enumerate(titles)
    ]})


def test_scan_and_save_a_position(web, app_setup):
    app_setup.write_text(json.dumps([
        {"name": "Similarweb", "source": "Greenhouse", "board_url": "https://job-boards.greenhouse.io/similarweb"}
    ]))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Junior Data Analyst", "Account Executive"))
    app = open_app("Scan")

    app.selectbox(key="scan_level").set_value("entry")
    app.button(key="scan_submit").click().run()

    table = app.dataframe[0].value
    assert table["Title"].tolist() == ["Junior Data Analyst"]  # technical positions only

    # Choosing reruns the page (as in a browser), and that turns the button on.
    app.multiselect(key="scan_save_choice").set_value(["1. Similarweb | Junior Data Analyst | Tel Aviv"]).run()
    app.button(key="scan_save").click().run()

    assert "Saved to the job tracker: Junior Data Analyst" in app.toast[0].value
    assert [job.title for job in database.list_jobs()] == ["Junior Data Analyst"]
    assert app.dataframe[0].value["Saved"].tolist() == ["interesting"]


def test_two_openings_of_the_same_job_can_both_be_chosen(web, app_setup):
    app_setup.write_text(json.dumps([
        {"name": "Similarweb", "source": "Greenhouse", "board_url": "https://job-boards.greenhouse.io/similarweb"}
    ]))
    web.pages[f"{GH_API}/similarweb/jobs"] = (200, gh_board("Student Developer", "Student Developer"))
    app = open_app("Scan")

    app.button(key="scan_submit").click().run()

    assert len(app.multiselect(key="scan_save_choice").options) == 2


def test_scan_with_no_companies_shows_nothing_found(web):
    app = open_app("Scan")
    app.button(key="scan_submit").click().run()
    assert not app.exception
    assert "Scanned **0** companies" in app.markdown[-1].value


# --- Companies ------------------------------------------------------------------------------------


def test_find_a_company_by_name_and_add_it(web):
    web.pages[f"{GH_API}/catonetworks/jobs"] = (200, gh_board("Backend Engineer"))
    app = open_app("Companies")

    app.text_input(key="company_name").input("Cato Networks")
    app.button(key="find_submit").click().run()

    assert any("Job board: https://job-boards.greenhouse.io/catonetworks" in t.value for t in app.text)

    app.button(key="add_company").click().run()

    assert [c.board_url for c in companies.user_companies()] == ["https://job-boards.greenhouse.io/catonetworks"]
    assert "My companies (1)" in [header.value for header in app.subheader]


def test_a_company_that_is_not_found(web):
    app = open_app("Companies")
    app.text_input(key="company_name").input("Unknown Company")
    app.button(key="find_submit").click().run()
    assert "No job board was found" in app.info[0].value


def test_remove_a_company(web):
    web.pages[f"{GH_API}/catonetworks/jobs"] = (200, gh_board("Backend Engineer"))
    companies.add("https://job-boards.greenhouse.io/catonetworks")
    app = open_app("Companies")

    app.button(key="remove_company").click().run()

    assert companies.user_companies() == []


# --- Errors and less common answers ------------------------------------------------------------


def test_an_answer_with_sources_a_notice_and_an_unknown_cost(monkeypatch):
    def agent(client, messages, user_input):
        return AgentResult(
            text="",
            notice="Stopped: the limit of 10 tool calls was reached.",
            sources=[("Careers", "https://example.com/jobs")],
            cost_usd=None,
        )

    monkeypatch.setattr(web, "run_agent", agent)
    app = open_app()
    app.chat_input[0].set_value("Find jobs").run()

    assert "1. [Careers](https://example.com/jobs)" in app.chat_message[1].markdown[0].value
    assert "limit of 10 tool calls" in app.warning[0].value
    assert any("cost unknown for this model" in caption.value for caption in app.caption)


def test_a_saved_job_shows_its_notes_and_posting_text():
    database.save_job("Backend Developer", "Some Startup", notes="Referred by Dana",
                      description="We need Python and SQL.")
    app = open_app("Job tracker")
    assert any("Referred by Dana" in text.value for text in app.text)
    assert any("We need Python and SQL." in text.value for text in app.text)


@pytest.mark.parametrize("page", ["Job tracker", "Scan", "Companies"])
def test_a_damaged_database_is_a_clear_error_on_every_page(page, web):
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.DB_PATH.write_text("this is not a database")
    app = open_app(page)
    if page == "Scan":
        app.button(key="scan_submit").click().run()

    assert not app.exception
    assert "could not be opened" in app.error[0].value


def test_find_needs_a_name_or_a_link(web):
    app = open_app("Companies")
    app.button(key="find_submit").click().run()
    assert "Type a company name or paste a link." in app.error[0].value


def test_find_with_a_link_that_is_not_a_job_board(web):
    app = open_app("Companies")
    app.text_input(key="company_link").input("https://www.example.com/careers")
    app.button(key="find_submit").click().run()
    assert not app.exception
    assert app.error, "an unknown site should be explained"
