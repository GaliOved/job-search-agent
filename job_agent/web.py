"""The Streamlit web app: a chat with the agent, plus pages that need no API.

Run from the project root:
    streamlit run app.py
    streamlit run app.py -- --demo     # demo mode: a recorded conversation (demo.py)

Streamlit runs the whole script again, from the top, after every click or
message. So what must survive between runs (the conversation, the last scan,
the money spent) lives in st.session_state, and the API client is created
only once (st.cache_resource).

Pages:
- Chat: the agent, with every step it took (which tool, why, what came back).
- Job tracker: the saved jobs. Change a status, add a note, add a job by hand.
- Scan: scan the companies' job boards directly, and save positions.
- Companies: the default list and the user's list. Add or remove companies.

Only the chat calls the Claude API, so only the chat costs money. The other
pages call the same Python functions that the agent's tools use, directly.

Safety: there is no button to apply for a job or to send anything. The app
runs on this computer only (localhost). It holds the API key, so it must not
be put on the internet as it is.
"""

import logging
import re
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import anthropic
import streamlit as st

from job_agent import companies, config, database, demo, tools
from job_agent.agent import AgentResult, run_agent
from job_agent.cli import describe_api_error, usage_line
from job_agent.companies import CompanyListError
from job_agent.database import STATUSES, TrackerError
from job_agent.job_boards import CompanyPositions, JobBoardError, PositionSummary
from job_agent.logs import setup_logging
from job_agent.tools import ToolError, display_path

PAGES = ("Chat", "Job tracker", "Scan", "Companies")

LEVEL_LABELS = {
    "any": "Any level",
    "entry": "Entry (student, junior, intern)",
    "mid": "Mid",
    "senior": "Senior (senior, lead, manager and up)",
}

# Streamlit gives a container with key "rtl-3" the CSS class "st-key-rtl-3".
# Hebrew messages get such a container, so they read right to left. Inside it,
# each paragraph finds its own direction (plaintext), so an English line in a
# Hebrew answer keeps its word order, and every line stays aligned right.
CSS = """
<style>
[class*="st-key-rtl-"] { direction: rtl; text-align: right; }
[class*="st-key-rtl-"] p, [class*="st-key-rtl-"] li { unicode-bidi: plaintext; text-align: right; }
[class*="st-key-rtl-"] pre, [class*="st-key-rtl-"] code { direction: ltr; unicode-bidi: isolate; }
</style>
"""

_URL = re.compile(r"https?://\S+")
_STRONG_LETTER = re.compile(r"[A-Za-z\u05d0-\u05ea]")


def is_hebrew(text: str) -> bool:
    """Is the first letter of the text (links left out) a Hebrew letter?"""
    match = _STRONG_LETTER.search(_URL.sub("", text))
    return match is not None and "\u05d0" <= match.group() <= "\u05ea"


def money(amount: float | None) -> str:
    """A cost for Streamlit text: "$" alone starts a math formula there, so it is escaped."""
    return "unknown" if amount is None else f"~\\${amount:.4f}"


def _flash(message: str) -> None:
    """Show a message after the next run (st.rerun clears the screen)."""
    st.session_state.flash = message


def _show_flash() -> None:
    # A toast floats over the page, so it is seen even far down a long page.
    if message := st.session_state.pop("flash", None):
        st.toast(message)


# --- Showing the agent's steps -------------------------------------------------


class StepCollector(logging.Handler):
    """Collects the agent's log messages during one request: its steps.

    The agent loop already logs every step (for the CLI and the log file), so
    the app only listens to the same log; the loop itself does not change.
    """

    def __init__(self, show: Callable[[str], object] | None = None) -> None:
        super().__init__(logging.INFO)
        self.steps: list[str] = []
        self.show = show
        self.thread = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        self.steps.append(message)
        # The scan reads job boards in other threads, and they log too. Streamlit
        # can draw only from the script's own thread, so those are only kept.
        if self.show is not None and record.thread == self.thread:
            self.show(message)


@contextmanager
def collecting_steps(show: Callable[[str], object] | None = None) -> Iterator[StepCollector]:
    collector = StepCollector(show)
    logger = logging.getLogger("job_agent")
    if logger.getEffectiveLevel() > logging.INFO:
        logger.setLevel(logging.INFO)
    logger.addHandler(collector)
    try:
        yield collector
    finally:
        logger.removeHandler(collector)


# --- Chat --------------------------------------------------------------------------


@st.cache_resource
def get_client() -> anthropic.Anthropic:
    # The SDK retries temporary failures (rate limits, server errors) by itself.
    return anthropic.Anthropic(api_key=config.get_api_key())


def demo_mode() -> bool:
    """`streamlit run app.py -- --demo`: Streamlit passes what follows "--" to the script."""
    return "--demo" in sys.argv[1:]


@st.cache_resource
def _demo_recording() -> dict:
    """Read the recording once, and from then on read job boards only from it."""
    recording = demo.load_recording()
    demo.use_recorded_boards(recording)
    return recording


def show_chat_item(index: int, item: dict) -> None:
    with st.chat_message(item["role"]):
        text = item.get("text") or ""
        if text:
            direction = "rtl" if is_hebrew(text) else "ltr"
            with st.container(key=f"{direction}-{index}"):
                st.markdown(text.replace("$", "\\$"))
        elif item["role"] == "assistant" and not item.get("notice"):
            st.markdown("_(no text in the answer)_")
        if item.get("sources"):
            st.markdown("**Sources:**\n" + "\n".join(
                f"{number}. [{title}]({url})" for number, (title, url) in enumerate(item["sources"], start=1)
            ))
        if item.get("notice"):
            (st.error if item.get("error") else st.warning)(item["notice"])
        if item.get("steps"):
            with st.expander(f"How the agent worked ({len(item['steps'])} steps)"):
                for step in item["steps"]:
                    st.text(step)
        if item.get("usage"):
            st.caption(item["usage"].replace("$", "\\$"))


def _answer(client: anthropic.Anthropic, prompt: str) -> None:
    """Run the agent on one message, showing its steps as they happen."""
    state = st.session_state
    state.chat.append({"role": "user", "text": prompt})
    show_chat_item(len(state.chat) - 1, state.chat[-1])

    with st.chat_message("assistant"):
        status = st.status("The agent is working...", expanded=True)
        with collecting_steps(status.text) as collector:
            try:
                result: AgentResult = run_agent(client, state.messages, prompt)
            except anthropic.APIError as error:
                # run_agent already removed this request from the history.
                result = None
                notice = describe_api_error(error)
            except demo.DemoError as error:
                result = None
                notice = f"Demo: {error}"

    if result is None:
        state.chat.append({"role": "assistant", "notice": notice, "error": True, "steps": collector.steps})
    else:
        if result.cost_usd is None:
            cost_text = "cost unknown for this model"
        elif "demo" in state:
            cost_text = f"the recording cost ~${result.cost_usd:.6f}; this replay is free"
        else:
            state.session_cost += result.cost_usd
            cost_text = f"~${result.cost_usd:.6f} (session total ~${state.session_cost:.6f})"
        state.chat.append({
            "role": "assistant",
            "text": result.text,
            "notice": result.notice,
            "sources": result.sources,
            "steps": collector.steps,
            "usage": usage_line(result, cost_text),
        })
    st.rerun()  # draw the whole conversation again, with the new answer in it


def chat_page() -> None:
    st.title("Chat with the agent")
    st.caption(
        "Ask in Hebrew or English, for example: find junior jobs, find jobs that fit my CV, "
        "save this job, I got an interview. You can paste a whole job posting too."
    )
    if "demo" in st.session_state:
        st.info(
            "**Demo mode.** A recorded conversation is replayed, with the fake CV in sample_data/. "
            "The agent loop, the tools and a temporary database run for real; Claude's answers and "
            "the job boards come from the recording. No API key is needed, and nothing is spent."
        )
    for index, item in enumerate(st.session_state.chat):
        show_chat_item(index, item)
    if "demo" in st.session_state:
        _demo_question(st.session_state.demo)
        return
    try:
        client = get_client()
    except config.ConfigError as error:
        st.error(str(error))
        st.chat_input("Ask about jobs", disabled=True)
        return
    if prompt := st.chat_input("Ask about jobs, or paste a job posting"):
        _answer(client, prompt)


def _demo_question(show: demo.Demo) -> None:
    """In demo mode the next recorded question is a button: the recording answers only those."""
    question = show.next_question()
    if question is None:
        st.success(
            "The demo is over. The saved job is on the Job tracker page. "
            "Press New conversation to watch it again."
        )
    elif st.button(f"Ask: {question}", key="demo_next", type="primary"):
        show.take_question()
        _answer(show.client, question)
    st.chat_input("Demo mode: use the button above", disabled=True)


# --- Job tracker ---------------------------------------------------------------------


def _job_row(job: database.Job) -> dict:
    return {
        "#": job.id,
        "Title": job.title,
        "Company": job.company,
        "Status": job.status,
        "Match": f"{job.score}/10" if job.score is not None else "",
        "Location": job.location,
        "Link": job.url or "",
        "Updated": job.updated_at[:10],
        "Notes": job.notes.replace("\n", "; "),
    }


def _add_job_form() -> None:
    with st.expander("Add a job by hand"):
        with st.form("add_job", clear_on_submit=True):
            title = st.text_input("Job title", key="add_title")
            company = st.text_input("Company", key="add_company")
            url = st.text_input("Link (optional)", key="add_url")
            location = st.text_input("Location (optional)", key="add_location")
            status = st.selectbox("Status", STATUSES, key="add_status")
            notes = st.text_input("Note (optional), e.g. who referred you", key="add_notes")
            description = st.text_area(
                "Posting text (optional). For a Comeet or Greenhouse link it is read by itself.",
                key="add_description",
            )
            if st.form_submit_button("Save job", key="add_job_submit"):
                try:
                    # The same function the agent's save_job tool runs.
                    message = tools.save_job(
                        title, company, url.strip() or None, location, description, notes, status
                    )
                except ToolError as error:
                    st.error(str(error))
                else:
                    _flash(message)
                    st.rerun()


def _update_job_form(jobs: list[database.Job]) -> None:
    st.subheader("Update a job")
    by_label = {f"#{job.id} {job.title} - {job.company}": job for job in jobs}
    job = by_label[st.selectbox("Job", list(by_label), key="update_job")]
    history = " -> ".join(f"{status} ({when[:10]})" for status, when in job.history)
    st.markdown(f"**History:** {history}")
    if job.notes:
        st.markdown("**Notes:**")
        st.text(job.notes)
    if job.description:
        with st.expander("Posting text"):
            st.text(job.description)
    with st.form("update_status"):
        new_status = st.selectbox("New status", STATUSES, index=STATUSES.index(job.status), key="new_status")
        note = st.text_input("Note (optional), e.g. the interview date", key="status_note")
        if st.form_submit_button("Update", key="update_submit"):
            try:
                updated, old_status = database.update_status(job.id, new_status, note.strip())
            except TrackerError as error:
                st.error(str(error))
            else:
                _flash(f"#{updated.id} {updated.title}: {old_status} -> {updated.status}")
                st.rerun()


def tracker_page() -> None:
    st.title("Job tracker")
    st.caption("Your saved jobs. Changes on this page are free: they need no API call.")
    _add_job_form()
    left, right = st.columns(2)
    status = left.selectbox("Status", ["all", *STATUSES], key="filter_status")
    company = right.text_input("Company name contains", key="filter_company")
    try:
        jobs = database.list_jobs(None if status == "all" else status, company.strip() or None)
    except TrackerError as error:
        st.error(str(error))
        return
    if not jobs:
        st.info("No saved jobs here. Save jobs from the Scan page, in the chat, or by hand above.")
        return
    st.dataframe(
        [_job_row(job) for job in jobs],
        hide_index=True,
        column_config={"Link": st.column_config.LinkColumn("Link")},
    )
    _update_job_form(jobs)


# --- Scan -------------------------------------------------------------------------------


def _show_scan(result: companies.ScanResult) -> None:
    positions = sorted(result.matches, key=lambda match: match[1].updated, reverse=True)
    others = sorted(result.others, key=lambda match: match[1].updated, reverse=True)
    st.markdown(
        f"Scanned **{result.companies}** companies: **{len(positions)}** positions found"
        + (f", and {len(others)} more at this level without the title words." if others else ".")
        + " All of them are open now."
    )
    if result.only_new and result.first_scan:
        st.info("This was the first scan, so no position can be new yet. Later scans will mark new ones.")
    if result.failed:
        st.warning("Could not read: " + "; ".join(f"{name} ({why})" for name, why in result.failed))
    listed = [*positions, *others]
    rows = [
        {
            "#": number,
            "Company": company,
            "Title": position.title,
            "Location": position.location,
            "Level": position.experience_level,
            "Updated": position.updated,
            "New": "NEW" if position.url in result.new_urls else "",
            "Saved": result.saved.get(position.url, ""),
            "Title words": "" if not result.title_words else ("yes" if (company, position) in result.matches else "no"),
            "Link": position.url,
        }
        for number, (company, position) in enumerate(listed, start=1)
    ]
    if not rows:
        return
    st.dataframe(rows, hide_index=True, column_config={"Link": st.column_config.LinkColumn("Link")})

    # The row number makes each choice unique: a company can have two positions
    # with the same title and place (two openings of one job).
    unsaved = {
        f"{number}. {company} | {position.title} | {position.location}": (company, position)
        for number, (company, position) in enumerate(listed, start=1)
        if position.url not in result.saved
    }
    chosen = st.multiselect("Save to the job tracker", list(unsaved), key="scan_save_choice")
    if st.button("Save the chosen positions", key="scan_save", disabled=not chosen):
        saved = []
        with st.spinner("Saving (and reading each posting's text)..."):
            for label in chosen:
                company, position = unsaved[label]
                try:
                    tools.save_job(position.title, company, position.url, position.location)
                except ToolError as error:
                    st.error(f"{label}: {error}")
                    continue
                result.saved[position.url] = "interesting"
                saved.append(position.title)
        if saved:
            _flash(f"Saved to the job tracker: {', '.join(saved)}")
            st.rerun()


def scan_page() -> None:
    st.title("Scan the job boards")
    st.caption(
        "Reads the job boards of the companies on both lists and shows their open technical "
        f"positions in {config.JOB_COUNTRY or 'any country'}. Free: no API call. It takes about 15 seconds."
    )
    with st.form("scan"):
        level = st.selectbox("Experience level", companies.LEVELS, format_func=LEVEL_LABELS.get, key="scan_level")
        words = st.text_input(
            "Title words (optional, comma-separated). Use broad areas, e.g. backend, data, security",
            key="scan_words",
        )
        only_new = st.checkbox("Only positions that earlier scans did not see", key="scan_only_new")
        if st.form_submit_button("Scan", key="scan_submit"):
            title_words = [word.strip() for word in words.split(",") if word.strip()] or None
            with st.spinner("Reading the job boards..."):
                try:
                    st.session_state.scan_result = companies.scan(level, title_words, only_new)
                except (CompanyListError, TrackerError) as error:
                    st.error(str(error))
    if st.session_state.get("scan_result") is not None:
        _show_scan(st.session_state.scan_result)


# --- Companies --------------------------------------------------------------------------


def _find_company_form() -> None:
    st.subheader("Add a company")
    st.caption(
        "By name, the app guesses the company's Greenhouse board for free. If that fails, paste "
        "a Comeet or Greenhouse link of the company, or ask the agent in the chat to search for it."
    )
    with st.form("find_company"):
        name = st.text_input("Company name", key="company_name")
        link = st.text_input("Or a Comeet / Greenhouse link (optional)", key="company_link")
        if st.form_submit_button("Find", key="find_submit"):
            st.session_state.found_board = None
            if not name.strip() and not link.strip():
                st.error("Type a company name or paste a link.")
            else:
                with st.spinner("Looking for the job board..."):
                    try:
                        board = companies.find_board(name.strip(), link.strip() or None)
                    except JobBoardError as error:
                        st.error(str(error))
                        board = None
                if board is None:
                    st.info("No job board was found. Try the company's Comeet or Greenhouse link.")
                st.session_state.found_board = board

    board: CompanyPositions | None = st.session_state.get("found_board")
    if board is not None:
        st.text(companies.describe_board(board))
        if st.button(f"Add {board.company} to my list", key="add_company"):
            try:
                company, added = companies.add(board.url)
            except (JobBoardError, CompanyListError, TrackerError) as error:
                st.error(str(error))
            else:
                st.session_state.found_board = None
                _flash(f"Added {company.name}." if added else f"{company.name} is already on a list.")
                st.rerun()


def _company_rows(items: list[companies.Company]) -> list[dict]:
    return [{"Company": c.name, "Site": c.source, "Job board": c.board_url} for c in items]


def companies_page() -> None:
    st.title("Companies")
    st.caption("The scan reads the job boards of the companies on both lists.")
    _find_company_form()
    links = {"Job board": st.column_config.LinkColumn("Job board")}
    try:
        mine = companies.user_companies()
        default = companies.default_companies()
    except (CompanyListError, TrackerError) as error:
        st.error(str(error))
        return

    st.subheader(f"My companies ({len(mine)})")
    if mine:
        st.dataframe(_company_rows(mine), hide_index=True, column_config=links)
        name = st.selectbox("Remove a company from my list", [c.name for c in mine], key="remove_choice")
        if st.button("Remove", key="remove_company"):
            try:
                companies.remove(name)
            except (CompanyListError, TrackerError) as error:
                st.error(str(error))
            else:
                _flash(f"Removed {name}.")
                st.rerun()
    else:
        st.caption("No companies yet. Add one above.")

    st.subheader(f"Default list ({len(default)})")
    st.dataframe(_company_rows(default), hide_index=True, column_config=links)


# --- The app ---------------------------------------------------------------------------


def _sidebar() -> str:
    state = st.session_state
    with st.sidebar:
        st.title("Job search agent")
        page = st.radio("Page", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        if "demo" in state:
            st.caption("Demo mode: no API key, nothing is spent.")
        st.caption(f"Model: {config.MODEL}")
        st.caption(f"CV: {display_path(config.CV_PATH)}")
        database_name = "a temporary demo database" if "demo" in state else display_path(config.DB_PATH)
        st.caption(f"Database: {database_name}")
        st.caption(f"Spent in this session: {money(state.session_cost)}")
        if st.button("New conversation", key="new_conversation"):
            state.messages, state.chat = [], []
            if "demo" in state:
                state.demo.restart()  # from the first question, with an empty database
            st.rerun()
        st.caption("The agent only suggests. It never applies for jobs or sends messages.")
    return page


def main() -> None:
    st.set_page_config(page_title="Job search agent", page_icon=":briefcase:", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    state = st.session_state
    if demo_mode() and "demo" not in state:
        try:
            state.demo = demo.Demo(_demo_recording())  # before the log starts: it moves the log too
        except demo.DemoError as error:
            st.error(str(error))
            st.stop()
    setup_logging(console=False)  # the log file only; the app shows the steps itself
    state.setdefault("messages", [])  # the conversation as the API sees it
    state.setdefault("chat", [])  # what the chat page shows: texts, steps, usage
    state.setdefault("session_cost", 0.0)
    page = _sidebar()
    _show_flash()
    {"Chat": chat_page, "Job tracker": tracker_page, "Scan": scan_page, "Companies": companies_page}[page]()
