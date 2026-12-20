# job-search-agent

[![Tests](https://github.com/GaliOved/job-search-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/GaliOved/job-search-agent/actions/workflows/tests.yml)

An AI agent that helps me with my job search. I chat with it in Hebrew or English
(for example: *"find student developer jobs in central Israel that match my CV"*),
and it decides by itself which tools to call, and in what order, until it can answer.

> **Status:** work in progress. I'm building it step by step as a learning project,
> and I use it for my own job search.

## Why I built it

I wanted to understand how AI agents work from the inside, so the agent loop is written
by hand on top of the raw [Anthropic tool-use API](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview),
with no agent frameworks.

## How the agent loop works

Claude can't run anything on my computer. It can only *ask* for a tool, and my program
decides whether to run it. One request goes like this
([`job_agent/agent.py`](job_agent/agent.py)):

```text
question ──► send the conversation + the tool list to Claude
                 │
                 ├─ stop_reason "tool_use" ──► run each requested tool, send back a
                 │                              tool_result with the same id, repeat
                 │
                 └─ anything else ───────────► Claude is done: show the answer
```

- **Limits:** at most 10 tool calls and about $0.05 per request (set in
  [`config.py`](job_agent/config.py)). When a limit is reached, the agent stops and says so.
- **Errors don't crash the chat:** a failing tool sends an error result back to Claude
  (`is_error: true`), and a failed API call removes the request from the history, so the
  conversation stays valid.
- **Tools can't be misused:** `read_cv` takes no arguments. The CV path comes from the
  config, so Claude can't make the agent read any other file.
- **Every step is logged**, on screen and in `private/agent.log`: what Claude is thinking,
  which tool it calls and why, and a summary of the result.
- **Two kinds of tools:** *client tools* (`read_cv`, `analyze_match`) run on my computer,
  inside the loop above. *Server tools* (`web_search`, `web_fetch`) run on Anthropic's
  servers: their calls and results arrive already inside Claude's response. A long
  server-tool turn can come back as `pause_turn`, and the loop sends it back to continue.

## Planned features

- **Two ways to use it:** a CLI chat, and a Streamlit web app (below) - *done*
- **Tools the agent can call:**
  - `read_cv` - extract text from my CV (PDF or plain text) - *done*
  - `web_search` - search the web for job postings (Claude's built-in web search tool) - *done*
  - `web_fetch` - read a posting from its URL (Claude's built-in web fetch tool); pasting
    the posting into the chat always works as a fallback - *done*
  - `analyze_match` - score a job against my CV, from 1 to 10. The model checks each
    requirement of the posting against the CV (met / partial / missing) in a separate
    request with structured outputs, validated by pydantic. Then **the code computes the
    score** with a fixed formula: a required item counts double, a partial match counts
    half, and `score = 1 + 9 x earned / possible`. The same checks always give the same
    score, and every point can be explained - *done*
  - `read_job_posting` - read a posting from Comeet or Greenhouse: says whether it is
    still open and returns its full text, or lists a company's open positions. One small
    adapter per site (`job_boards.py`): Comeet pages load the job with JavaScript, so the
    adapter reads the job data embedded in the page; Greenhouse has a public Job Board API.
    For a closed posting it also lists the company's other open positions. Adding a site
    means adding one adapter - *done*
  - **Only jobs in Israel:** the reader leaves out jobs located elsewhere. The filter is in
    code (`JOB_COUNTRY` in `config.py`), not only in the prompt, so it does not depend on
    the model remembering a rule - and a job abroad costs no tokens for its text - *done*
  - **Company lists and `scan_companies`:** web search returns many postings that have
    already closed, but a company's own job board only shows open positions. So the agent
    also scans the boards of a default list of 86 tech companies with positions in Israel
    (`default_companies.json`) and of companies the user added. The code keeps technical
    positions in Israel - anything related to code, such as software, data, cyber or QA, at
    any level - and the agent can narrow them by experience level (entry, mid, senior) or by
    words in the title. Reading the boards costs no API tokens: only the matches go to
    Claude - *done*
  - **Adding a company by name:** `find_company` first guesses the company's Greenhouse
    board from its name, for free. If that fails, the agent finds the board with one web
    search. The user confirms what was found before `add_company` saves it, and the saved
    name comes from the job board, not from the model. The user's list is private
    (in the database, below) - *done*
  - **Finding jobs works in two steps:** the agent scans the company boards and searches the
    web, checks each search result with `read_job_posting` and lists only the postings that
    are still open, plus fitting open positions at companies whose posting has closed. It ranks them with `analyze_match`
    only when asked, because each analysis costs tokens. A job text can always be pasted
    with `/paste`.
  - **Job tracker** (`save_job` / `list_jobs` / `update_status`, in
    [`database.py`](job_agent/database.py)): my own list of jobs, each with a status -
    interesting, applied, interview, rejected or offer - and a timeline of its status
    changes. Any job can be saved: one the agent found, a pasted posting, or only a title
    and a company, for a job I applied to somewhere the agent can't reach. The agent saves
    or changes a job only when I ask, and the status comes from what I said. For a Comeet
    or Greenhouse link, the program reads the posting text itself (free), instead of the
    model copying it (output tokens). Every `analyze_match` result is saved, and the
    tracker shows the latest score, so a score is always computed by the code. Scans mark
    positions that no earlier scan saw (`NEW`) and positions I already saved. `/jobs`
    shows the tracker with no API call - *done*
  - **The database:** one SQLite file in `private/` (Python's built-in `sqlite3`, no
    server). Every query is parameterized (`?` placeholders), so a job title can't inject
    SQL. The database enforces its own rules - `NOT NULL`, `CHECK` (only the five
    statuses, scores 1-10), `UNIQUE` links and foreign keys - and every change runs in a
    transaction: all of it is saved, or none of it.
- **Limits:** a maximum number of steps and a cost limit per request - *done*
- **Transparency:** every agent step is logged (which tool, why, and a result summary) - *done*
- **Demo mode:** replays a recorded session, so anyone can see the agent work without an API key.

## Safety and privacy

- The agent **never** applies to jobs or sends messages. It only suggests; I decide.
  It changes the job tracker only when I ask, and never assumes I applied somewhere.
- The agent never invents experience or skills: facts about me come only from my CV.
- No scraping of sites that forbid it. Pages are read with Claude's web fetch tool,
  which respects each site's `robots.txt` and only fetches URLs that already appeared in
  the conversation, or with `read_job_posting` (below). LinkedIn, Indeed and Glassdoor
  are blocked for fetching.
- `read_job_posting` reads only Comeet and Greenhouse hosts (so it cannot send data
  anywhere else), checks each site's `robots.txt` first, and reads one page at a time,
  only when the agent asks - like a browser would.
- Before adding a site, I check its terms of use, not only its `robots.txt`. The Israeli
  job boards did not allow it: Drushim's terms forbid collecting information with
  automated software, AllJobs blocks automated visitors with a bot-protection service,
  and JobMaster's terms forbid copying its content or passing it to a third party
  without written consent. So there are no adapters for them.
- Web search covers only job-board systems with single postings: Comeet (used by many
  Israeli companies) and Greenhouse. A search of the whole web mostly returned pages that
  list many jobs, which the agent cannot analyze. Lever is left out because its
  `robots.txt` blocks Anthropic's crawlers. `WEB_SEARCH_ALLOWED_DOMAINS` in `config.py`
  changes the list, or turns the limit off.
- Web pages and job postings are treated as data: the agent is told to ignore any
  instructions inside them (prompt injection).
- The API key lives in `.env`, and all personal data (real CV, job database, logs) lives in
  `private/`. Both are in `.gitignore`.

## Tech stack

Python 3.12+ · Anthropic Python SDK · pydantic · SQLite · pypdf · Streamlit · pytest

## Setup

```bash
git clone https://github.com/GaliOved/job-search-agent.git
cd job-search-agent
python3 -m venv .venv
source .venv/bin/activate         # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env              # Windows: copy .env.example .env
```

Then open `.env` and add your Anthropic API key.

The agent reads the CV file set by `CV_PATH` in `.env`. To try it without a real CV,
use the fake sample CV: `CV_PATH=sample_data/sample_cv.pdf`.

## Usage

Start the chat (with the virtual environment active):

```bash
python -m job_agent.cli
```

Type a message in Hebrew or English. Commands: `/paste` sends a text with several
lines, such as a job description (end it with a line that says `/end`), `/jobs` shows
the saved jobs (`/jobs applied` shows one status; no API call), `/reset` starts a new
conversation, `/stats` shows usage so far, `/help` shows the commands, `/exit` quits.

While the agent works, each step is printed with an `[agent]` prefix. After each answer
the chat shows how many API calls, tool calls and tokens were used, and an estimated cost
(for that request and for the whole session).
The default model is the cheapest one (`claude-haiku-5-5`); to use another model,
set `ANTHROPIC_MODEL` in `.env`.

Each web search costs $0.01 on top of tokens, and a request may run at most 2 of them.
Search results stay in the conversation and are sent again with every later call, so
the agent uses **prompt caching**: the server keeps the start of each request for 5
minutes, and re-sending it costs 10x less than normal input. Still, `/reset` when you
switch to a new topic.

## The web app

```bash
streamlit run app.py
```

It opens in the browser, with four pages ([`job_agent/web.py`](job_agent/web.py)):

- **Chat** - the agent. Under each answer, "How the agent worked" lists every step: which
  tool it called, why, and what came back. The steps appear live while it works, and each
  answer shows what it cost. Hebrew messages are shown right to left.
- **Job tracker** - the saved jobs in a table, filtered by status or company. Change a
  status, add a note, or add a job by hand (for example, one I applied to by email).
- **Scan** - scan the company job boards directly, by level and title words, and save
  positions to the tracker. New and saved positions are marked.
- **Companies** - both company lists. Add a company by name (a free Greenhouse guess, or a
  Comeet / Greenhouse link) and confirm it before it is saved, or remove one.

Only the chat calls the Claude API. The other pages call the same Python functions as the
agent's tools, directly, so they cost nothing. The app shows the agent's steps without
changing the agent loop: it listens to the same log messages the CLI prints.

The app holds the API key, so it runs on this computer only: `.streamlit/config.toml`
binds it to `localhost`, hides Streamlit's "Deploy" button and turns off its usage
statistics.

## Demo mode: try it without an API key

```bash
python -m job_agent.cli --demo       # in the terminal: press Enter to ask each question
streamlit run app.py -- --demo       # in the web app: press the button
```

Demo mode replays one real, recorded conversation with Noa, a fake CS student
([`sample_data/sample_cv.txt`](sample_data/sample_cv.txt)): the agent reads her CV,
scans 86 company job boards, compares two jobs with her CV, saves the better one, and
marks it as applied. No API key is needed, nothing is spent, and nothing goes online.

Like a flight simulator replaying a recorded flight, the cockpit is real and only the
view outside comes from the recording ([`job_agent/demo.py`](job_agent/demo.py)):

- **Recorded** - only what comes from outside the computer: Claude's answers, in order,
  and what the job boards returned
  ([`sample_data/demo_recording.json`](sample_data/demo_recording.json), December 2026).
- **Run for real** - the agent loop, the tools, the safety limits, the step log, and a
  fresh database in a temporary folder. Your own CV, database and log are never touched.

The demo answers only its recorded questions, since Claude's recorded answers fit only
those. A test replays the recording on every push, so a code change that breaks the
agent is caught. To record it again (real API calls, about $0.02; it asks first):
`python -m job_agent.demo record`.

## Tests

```bash
pytest                                     # all the tests
pytest --cov=job_agent --cov-report=term   # and how much of the code they run
```

The tests use a fake Claude client and a fake internet, so they make no API calls and
cost nothing. The web app is tested without a browser, with Streamlit's `AppTest`.
Each test gets its own empty database and log file, so the tests never touch the real
ones in `private/`.

About 260 tests run about 96% of the code. GitHub runs them on every push, on the
oldest Python the project supports (3.12) and the newest (3.14)
([workflow](.github/workflows/tests.yml)).

## Roadmap

- [x] Project setup
- [x] Basic chat with the Claude API
- [x] Agent loop + `read_cv` tool
- [x] Job tools: web search, web fetch, `analyze_match`
- [x] Job tracker (SQLite)
- [x] Streamlit UI
- [ ] Tests, limits, demo mode, architecture diagram

## License

[MIT](LICENSE)
