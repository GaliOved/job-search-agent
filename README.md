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

## Planned features

- **Chat interface:** a CLI first, then a Streamlit web UI with a job tracker table.
- **Tools the agent can call:**
  - `read_cv` - extract text from my CV (PDF)
  - `search_jobs` - search the web for job postings
  - `get_job_details` - get the full text of a posting (from a URL or pasted text)
  - `analyze_match` - score a job against my CV (1-10), with matching and missing skills
  - `save_job` / `list_jobs` / `update_status` - a job tracker in SQLite
  - `draft_cover_letter` - a tailored cover letter based only on facts from my CV
- **Limits:** a maximum number of steps and a cost limit per request.
- **Transparency:** every agent step is logged (which tool, why, and a result summary).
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

## Usage

Start the chat (with the virtual environment active):

```bash
python -m job_agent.cli
```

Type a message in Hebrew or English. Commands: `/reset` starts a new conversation,
`/stats` shows usage so far, `/help` shows the commands, `/exit` quits.

After each answer the chat shows how many tokens were used and an estimated cost
(for that answer and for the whole session).
The default model is the cheapest one (`claude-haiku-5-5`); to use another model,
set `ANTHROPIC_MODEL` in `.env`.

## Roadmap

- [x] Project setup
- [x] Basic chat with the Claude API
- [ ] Agent loop + `read_cv` tool
- [ ] Job tools: `search_jobs`, `get_job_details`, `analyze_match`
- [ ] Job tracker (SQLite)
- [ ] Cover letter drafting
- [ ] Streamlit UI
- [ ] Tests, limits, demo mode, architecture diagram

## License

[MIT](LICENSE)
