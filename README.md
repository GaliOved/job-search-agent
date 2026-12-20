# job-search-agent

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

## Planned features

- **Chat interface:** a CLI first, then a Streamlit web UI with a job tracker table.
- **Tools the agent can call:**
  - `read_cv` - extract text from my CV (PDF or plain text) - *done*
  - `search_jobs` - search the web for job postings
  - `get_job_details` - get the full text of a posting (from a URL or pasted text)
  - `analyze_match` - score a job against my CV (1-10), with matching and missing skills
  - `save_job` / `list_jobs` / `update_status` - a job tracker in SQLite
  - `draft_cover_letter` - a tailored cover letter based only on facts from my CV
- **Limits:** a maximum number of steps and a cost limit per request - *done*
- **Transparency:** every agent step is logged (which tool, why, and a result summary) - *done*
- **Demo mode:** replays a recorded session, so anyone can see the agent work without an API key.

## Safety and privacy

- The agent **never** applies to jobs or sends messages. It only suggests; I decide.
- Cover letters use only facts from my CV. The agent must never invent experience or skills.
- The web search respects site terms: no scraping of sites that forbid it (such as LinkedIn).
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

Type a message in Hebrew or English. Commands: `/reset` starts a new conversation,
`/stats` shows usage so far, `/help` shows the commands, `/exit` quits.

While the agent works, each step is printed with an `[agent]` prefix. After each answer
the chat shows how many API calls, tool calls and tokens were used, and an estimated cost
(for that request and for the whole session).
The default model is the cheapest one (`claude-haiku-5-5`); to use another model,
set `ANTHROPIC_MODEL` in `.env`.

## Tests

```bash
pytest
```

The tests use a fake Claude client, so they make no API calls and cost nothing.

## Roadmap

- [x] Project setup
- [x] Basic chat with the Claude API
- [x] Agent loop + `read_cv` tool
- [ ] Job tools: `search_jobs`, `get_job_details`, `analyze_match`
- [ ] Job tracker (SQLite)
- [ ] Cover letter drafting
- [ ] Streamlit UI
- [ ] Tests, limits, demo mode, architecture diagram

## License

[MIT](LICENSE)
