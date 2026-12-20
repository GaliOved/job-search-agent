# job-search-agent

[![Tests](https://github.com/GaliOved/job-search-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/GaliOved/job-search-agent/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An AI agent for my job search in Israel. I chat with it in Hebrew or English, and it
decides by itself which tools to call, and in what order: it reads my CV, scans the job
boards of 86 tech companies, ranks jobs against my CV with a score that **the code**
computes, and keeps a job tracker. It only suggests: it never applies or sends anything.

The agent loop is written by hand on the raw
[Claude tool-use API](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview),
with no agent frameworks, because I wanted to understand how agents work from the inside.
I use it for my own job search.

**Try it in a minute, with no API key** ([more about demo mode](#demo-mode)):

```bash
git clone https://github.com/GaliOved/job-search-agent.git && cd job-search-agent
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
streamlit run app.py -- --demo       # or, in the terminal: python -m job_agent.cli --demo
```

![The chat: the agent compared two jobs with the CV, saved the better one, and shows every step it took](docs/images/chat.png)

## What it does

- **Finds open jobs.** It scans the job boards of 86 tech companies with offices in
  Israel (Comeet and Greenhouse), and can search the web for more. It keeps only open,
  technical positions in Israel, at the level that fits the CV.
- **Ranks a job against the CV, from 1 to 10.** The model checks each requirement of the
  posting against the CV (met, partial or missing), and the code turns those checks into
  a score with a fixed formula, so every point can be explained.
- **Tracks my applications.** A job tracker in SQLite: interesting, applied, interview,
  rejected, offer, with a timeline and notes. Any job can be saved, even one the agent
  can't reach (a title and a company are enough).
- **Shows how it thinks.** Every step is shown and logged: what Claude was thinking, which
  tool it called and why, what came back, and what each request cost.
- **Two ways to use it:** a CLI chat, and a Streamlit web app with free pages for the
  tracker, the scan and the company lists.

| Job tracker | Scan of the company job boards |
| --- | --- |
| ![The job tracker](docs/images/tracker.png) | ![The scan page](docs/images/scan.png) |

## Architecture

```mermaid
flowchart LR
    CLI["CLI chat<br/>cli.py"] --> LOOP
    WEB["Web app<br/>web.py (Streamlit)"] --> LOOP
    LOOP["Agent loop<br/>agent.py"] <-->|"conversation + tool list,<br/>tool calls back"| API["Claude API"]
    API --> SERVER["Server tools:<br/>web_search, web_fetch"]
    LOOP -->|"runs the tools<br/>Claude asks for"| TOOLS["Tools<br/>tools.py"]
    WEB -.->|"free pages call<br/>the tools directly"| TOOLS
    TOOLS --> CV["CV file<br/>(private)"]
    TOOLS --> MATCH["matching.py<br/>checks + score formula"]
    MATCH -->|"structured output"| API
    TOOLS --> COMPANIES["companies.py<br/>86 companies, scan"]
    COMPANIES --> BOARDS["job_boards.py<br/>Comeet + Greenhouse,<br/>robots.txt check"]
    BOARDS --> NET(("Company<br/>job boards"))
    TOOLS --> DB[("SQLite<br/>database.py")]
```

| File | What it does |
| --- | --- |
| [`agent.py`](job_agent/agent.py) | The agent loop, the system prompt, the limits and the cost estimate |
| [`tools.py`](job_agent/tools.py) | The tools Claude can call: their schemas, input checks and error handling |
| [`matching.py`](job_agent/matching.py) | The CV-to-job check (structured outputs + pydantic) and the score formula |
| [`job_boards.py`](job_agent/job_boards.py) | One small adapter per job board, with a `robots.txt` check |
| [`companies.py`](job_agent/companies.py) | The company lists and the parallel scan of their boards |
| [`database.py`](job_agent/database.py) | The job tracker in SQLite |
| [`cli.py`](job_agent/cli.py), [`web.py`](job_agent/web.py) | The two user interfaces |
| [`demo.py`](job_agent/demo.py) | Demo mode: records and replays a conversation |
| [`config.py`](job_agent/config.py) | Every setting in one place: model, limits, paths |

### The agent loop

Claude can't run anything on my computer. It can only *ask* for a tool, and my program
decides whether to run it. One request goes like this:

```text
question ──► send the conversation + the tool list to Claude
                 │
                 ├─ stop_reason "tool_use" ──► run each requested tool, send back a
                 │                              tool_result with the same id, repeat
                 │
                 └─ anything else ───────────► Claude is done: show the answer
```

- **Limits:** at most 10 tool calls and about $0.05 per request. When a limit is reached,
  the agent stops and says so.
- **Errors don't crash the chat:** a failing tool sends an error result back to Claude
  (`is_error: true`), and a failed API call removes the request from the history, like a
  rolled-back transaction, so the conversation stays valid.
- **Two kinds of tools:** *client tools* run on my computer, inside the loop above.
  *Server tools* (`web_search`, `web_fetch`) run on Anthropic's servers: their calls and
  results arrive already inside Claude's answer. A long server-tool turn can come back as
  `pause_turn`, and the loop sends it back to continue.

### The tools

| Tool | What it does |
| --- | --- |
| `read_cv` | Reads the CV (PDF or text). It takes no arguments: the path comes from the config, so Claude can't make it read another file. |
| `scan_companies` | Scans the company job boards and returns open technical positions in Israel, by level and title words. Free: no tokens for the boards. |
| `read_job_posting` | Reads one Comeet or Greenhouse posting: is it still open, and its full text. For a closed posting, the company's other open positions. |
| `analyze_match` | Scores a job against the CV, from 1 to 10 (below). |
| `find_company`, `add_company`, `remove_company`, `list_companies` | Manage my own company list. I confirm a company before it is added. |
| `save_job`, `list_jobs`, `update_status` | The job tracker. The agent changes it only when I ask. |
| `web_search`, `web_fetch` | Claude's own server tools. Search covers only Comeet and Greenhouse pages; fetch can't open LinkedIn, Indeed or Glassdoor. |

## Design decisions

- **The code computes the score, not the model.** The model fills in a form (structured
  outputs, validated by pydantic): each requirement, required or an advantage, met,
  partial or missing, with the CV fact behind it. Then a fixed formula gives the score: a
  required item counts double, a partial match counts half, and
  `score = 1 + 9 × earned / possible`. The same checks always give the same score.
- **Company job boards first, web search second.** Web search returned many postings that
  had already closed, but a company's own board lists only open positions. Reading the
  boards costs no tokens: only the matches go to Claude.
- **Rules live in code, not only in the prompt.** "Only jobs in Israel" and "only
  technical roles" are filters in code, so they don't depend on the model remembering a
  rule, and a job abroad costs no tokens.
- **The program copies data, not the model.** When a job is saved from a link, the program
  reads the posting text itself, instead of Claude copying it (output tokens cost the
  most). A saved job is ranked by its number, not by sending its text again.
- **Cheap by default.** The cheapest model (Claude Haiku) with low effort, one setting to
  change it, and **prompt caching**: every call in the loop re-sends the whole
  conversation, and reading it from the cache costs 10x less.
- **SQLite with rules of its own.** Parameterized queries (no SQL injection), `CHECK`,
  `NOT NULL`, `UNIQUE` and foreign keys, and every change in a transaction.
- **The web app listens to the log.** The agent loop already logs every step for the CLI,
  so the web app shows the steps by listening to the same log. The loop didn't change.

## Safety and privacy

- The agent **never** applies to jobs or sends messages. It only suggests; I decide.
  It changes the job tracker only when I ask, and never assumes I applied somewhere.
- The agent never invents experience or skills: facts about me come only from my CV.
- No scraping of sites that forbid it. `read_job_posting` reads only Comeet and Greenhouse
  hosts, checks each site's `robots.txt` first, and reads one page at a time, only when
  the agent asks, like a browser would. Claude's web fetch tool also respects
  `robots.txt`; LinkedIn, Indeed and Glassdoor are blocked for fetching.
- Before adding a site, I check its terms of use, not only its `robots.txt`. The Israeli
  job boards did not allow it: Drushim's terms forbid collecting information with
  automated software, AllJobs blocks automated visitors, and JobMaster's terms forbid
  copying its content. So there are no adapters for them. Lever is left out because its
  `robots.txt` blocks Anthropic's crawlers.
- Web pages and job postings are treated as data: the agent is told to ignore any
  instructions inside them (prompt injection).
- The API key lives in `.env`, and all personal data (the real CV, the job database, the
  logs) lives in `private/`. Both are in `.gitignore`. The tests and the demo use a fake CV.
- The web app holds the API key, so it runs on this computer only:
  [`.streamlit/config.toml`](.streamlit/config.toml) binds it to `localhost`, hides
  Streamlit's "Deploy" button and turns off its usage statistics.

## Setup

```bash
git clone https://github.com/GaliOved/job-search-agent.git
cd job-search-agent
python3 -m venv .venv
source .venv/bin/activate         # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env              # Windows: copy .env.example .env
```

Then open `.env` and add your Anthropic API key. The agent reads the CV file set by
`CV_PATH` in `.env`; to try it without a real CV, use the fake one:
`CV_PATH=sample_data/sample_cv.pdf`.

## Usage

**The web app:**

```bash
streamlit run app.py
```

- **Chat** - the agent. Under each answer, "How the agent worked" lists every step, live
  while it works, and the answer's cost. Hebrew messages are shown right to left.
- **Job tracker** - the saved jobs, filtered by status or company. Change a status, add a
  note, or add a job by hand (for example, one I applied to by email).
- **Scan** - scan the company job boards by level and title words, and save positions.
  New positions and saved ones are marked.
- **Companies** - both company lists. Add a company by name or by its job board link,
  confirm it, or remove one.

Only the chat calls the Claude API. The other pages call the tools' functions directly,
so they cost nothing.

**The CLI:**

```bash
python -m job_agent.cli
```

Commands: `/paste` sends a text with several lines, such as a job description (end it
with a line that says `/end`), `/jobs` shows the saved jobs (`/jobs applied` shows one
status; no API call), `/reset` starts a new conversation, `/stats` shows usage so far,
`/help` shows the commands, `/exit` quits. Each step is printed with an `[agent]` prefix,
and each answer ends with its API calls, tokens and estimated cost.

**Costs:** the default model is the cheapest (`claude-haiku-5-5`); set `ANTHROPIC_MODEL`
in `.env` for another one. A web search costs $0.01 on top of tokens, and a request may
run at most 2 of them. Use `/reset` (or "New conversation") when you switch topics, so
old search results are not sent again.

## Demo mode

```bash
python -m job_agent.cli --demo       # in the terminal: press Enter to ask each question
streamlit run app.py -- --demo       # in the web app: press the button
```

Demo mode replays one real, recorded conversation with Noa, a fake CS student
([`sample_data/sample_cv.txt`](sample_data/sample_cv.txt)): the agent reads her CV,
scans the 86 company job boards, compares two jobs with her CV, saves the better one,
and marks it as applied. No API key is needed, nothing is spent, and nothing goes online.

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
cost nothing. The web app is tested without a browser, with Streamlit's `AppTest`. Each
test gets its own empty database and log file, so the tests never touch the real ones in
`private/`.

About 280 tests run about 95% of the code. GitHub runs them on every push, on the oldest
Python the project supports (3.12) and the newest (3.14)
([workflow](.github/workflows/tests.yml)).

## Tech stack

Python 3.12+ · Anthropic Python SDK (tool use, structured outputs, prompt caching) ·
pydantic · SQLite · pypdf · Streamlit · pytest · GitHub Actions

## Roadmap

- [x] Project setup
- [x] Basic chat with the Claude API
- [x] Agent loop + `read_cv` tool
- [x] Job tools: web search, web fetch, `analyze_match`
- [x] Job boards: Comeet and Greenhouse adapters, company lists and scan
- [x] Job tracker (SQLite)
- [x] Streamlit UI
- [x] Tests, limits, demo mode, architecture diagram

## License

[MIT](LICENSE)
