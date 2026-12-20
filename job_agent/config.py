"""Central configuration: every setting the app needs, in one place.

Values come from environment variables (loaded from .env) with safe defaults.
To change the model or a limit, change it here or in .env - never anywhere else.
"""

import os
from pathlib import Path
from typing import NamedTuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from the project root. Variables that are already set in the real
# environment win over the values in .env (load_dotenv does not override them).
load_dotenv(PROJECT_ROOT / ".env")


class ConfigError(Exception):
    """A required setting is missing or invalid."""


# --- Model ---------------------------------------------------------------

# The cheapest suitable model for development. For real use, switch to a
# stronger model by setting ANTHROPIC_MODEL in .env (no code change needed).
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

# Upper limit for the length of one answer, in tokens. It is only a ceiling:
# you pay for the tokens actually written, not for this number.
# 4096 leaves room for a list of jobs with links (Hebrew uses more tokens).
MAX_TOKENS = 4096

# How much the model thinks before answering: low | medium | high | xhigh | max.
# Thinking tokens are billed as output tokens, so "low" keeps a simple chat cheap.
EFFORT = "low"

# "summarized" returns a short, readable summary of the model's thinking, so the
# log can show how the agent "thinks". It costs the same as hiding it ("omitted").
THINKING_DISPLAY = "summarized"

# Hebrew verbs and pronouns have a gender, so the agent needs to know how to
# address the user: "feminine" or "masculine".
HEBREW_ADDRESS_FORM = os.getenv("HEBREW_ADDRESS_FORM", "feminine")

# --- Agent limits (safety and cost) ---------------------------------------

# One user request may run at most this many tools. Stops endless tool loops.
MAX_TOOL_CALLS_PER_REQUEST = 10

# One user request stops once its estimated cost reaches this many USD.
# Checked between API calls, so the last call can go slightly past it.
MAX_COST_PER_REQUEST_USD = 0.05

# Tool results longer than this are cut, so one huge file or web page cannot
# fill the context (and the bill). 20,000 characters is about 5,000 tokens.
MAX_TOOL_RESULT_CHARS = 20_000

# The server can pause a long web search turn ("pause_turn"); the loop then
# continues it. This caps the continuations, like any retry loop.
MAX_PAUSE_CONTINUATIONS = 3

# --- Web tools (they run on Anthropic's servers, not on this computer) -----

# Web search costs extra for every search (see WEB_SEARCH_PRICE_USD).
WEB_SEARCH_MAX_USES = 2  # per request; each search adds ~9K tokens of results

# Web search covers only these job-board systems. A search of the whole web
# mostly returns pages that list many jobs, while the agent needs single
# postings it can analyze. Comeet is used by many Israeli companies, and
# Greenhouse pages can be read by web fetch. Lever is left out: its robots.txt
# blocks Anthropic's crawlers. Subdomains are included (greenhouse.io covers
# job-boards.greenhouse.io). Set to None to search the whole web.
WEB_SEARCH_ALLOWED_DOMAINS: list[str] | None = ["comeet.com", "greenhouse.io"]

# Search results are localized to Israel. (The country code "IL" is rejected
# by the API as unsupported, so the location is given as a city and time zone.)
WEB_SEARCH_LOCATION = {"type": "approximate", "city": "Tel Aviv", "timezone": "Asia/Jerusalem"}

# Web fetch reads one page from a URL. It has no extra fee (only tokens), it
# respects each site's robots.txt, and it only fetches URLs that already
# appeared in the conversation (a protection against leaking data).
WEB_FETCH_MAX_USES = 3  # per request
WEB_FETCH_MAX_CONTENT_TOKENS = 10_000  # longer pages are cut

# Sites whose terms of use forbid automated scraping: never fetched. They can
# still show up as links in search results, for the user to open herself.
WEB_FETCH_BLOCKED_DOMAINS = ["linkedin.com", "indeed.com", "glassdoor.com"]

# --- Cost estimates ------------------------------------------------------

class Prices(NamedTuple):
    """USD per 1 million tokens of each kind."""

    input: float
    output: float
    cache_write: float  # input saved to the prompt cache (5-minute lifetime)
    cache_read: float  # input read back from the cache - the cheap part


# Used only to show cost estimates; the real bill is in the Claude Console.
# Prices as of Dec 2026 - see
# https://platform.claude.com/docs/en/about-claude/pricing
PRICES_PER_MILLION_TOKENS = {
    "claude-haiku-5-5": Prices(0.10, 0.50, 0.125, 0.01),  # prompts up to 100K tokens
    "claude-sonnet-5-5": Prices(2.00, 10.00, 2.50, 0.10),
    "claude-opus-5-5": Prices(4.00, 20.00, 5.00, 0.20),
}

# Web search is billed per search, on top of tokens: $10 per 1,000 searches.
# See https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
WEB_SEARCH_PRICE_USD = 0.01

# --- Job boards (the read_job_posting tool, see job_boards.py) -------------

# Sent with every request to a job board, so the site knows what is reading it.
JOB_BOARD_USER_AGENT = "job-search-agent/0.1 (personal job-search assistant)"
JOB_BOARD_TIMEOUT_SECONDS = 20
JOB_BOARD_MAX_PAGE_BYTES = 5_000_000  # a Comeet page is about 200 KB
JOB_BOARD_MAX_LISTED_POSITIONS = 40  # in a company's list of open positions

# Only jobs in this country are shown (None means any country). Job boards
# write locations in many ways ("Tel Aviv", "Herzliya, Israel", "Israel:
# Haifa"), so a location counts if it names the country or one of these places.
JOB_COUNTRY: str | None = "Israel"
JOB_COUNTRY_CODE = "IL"  # Comeet gives a country code with each location
JOB_COUNTRY_PLACES = (
    "Tel Aviv", "Jerusalem", "Haifa", "Herzliya", "Herzlia", "Ramat Gan", "Petah Tikva",
    "Petach Tikva", "Netanya", "Rehovot", "Raanana", "Ra'anana", "Kfar Saba", "Hod Hasharon",
    "Yokneam", "Caesarea", "Beer Sheva", "Be'er Sheva", "Beersheba", "Holon", "Rishon",
    "Modiin", "Modi'in", "Bnei Brak", "Or Yehuda", "Airport City", "Rosh HaAyin", "Lod",
    "Ashdod", "Nazareth", "Givatayim", "Ness Ziona", "Bat Yam", "Kiryat Gat",
    "ישראל", "תל אביב", "ירושלים", "חיפה", "הרצליה", "רמת גן", "פתח תקווה", "נתניה",
    "רחובות", "רעננה", "כפר סבא", "באר שבע", "חולון",
)

# --- Paths ---------------------------------------------------------------

# Relative paths are resolved from the project root.
# For tests and demos, set CV_PATH=sample_data/sample_cv.pdf (a fake CV).
CV_PATH = PROJECT_ROOT / os.getenv("CV_PATH", "private/my_cv.pdf")

# Each agent step is logged here. private/ is ignored by git.
LOG_PATH = PROJECT_ROOT / "private" / "agent.log"

# The private SQLite database (database.py): the job tracker, match analyses,
# positions seen in scans and the user's company list. For demos with the fake
# CVs, use another file, e.g. DB_PATH=private/demo.db, to keep the real one clean.
DB_PATH = PROJECT_ROOT / os.getenv("DB_PATH", "private/job_search.db")

# Before the database, the user's company list was this file. If it exists, it
# is moved into the database once (and kept as companies.json.bak).
OLD_USER_COMPANIES_PATH = PROJECT_ROOT / "private" / "companies.json"

# --- Company scan (companies.py) -------------------------------------------

# The scan keeps technical hi-tech positions: anything related to code
# (software, data, cyber, QA, DevOps...), at any level. A title counts if it
# has one of TECH_ROLE_WORDS and none of NON_TECH_WORDS (whole words, any
# case). It is a coarse first filter: Claude then picks by the user's request.
TECH_ROLE_WORDS = (
    "engineer", "engineering", "developer", "development", "software", "programmer",
    "backend", "back-end", "frontend", "front-end", "full stack", "fullstack", "full-stack",
    "devops", "devsecops", "sre", "site reliability", "cloud", "infrastructure", "platform",
    "data", "database", "dba", "sql", "bi", "analytics", "machine learning", "ml", "ai",
    "algorithm", "algorithms", "research", "researcher", "scientist",
    "security", "cyber", "cybersecurity", "soc", "penetration", "pentest", "threat",
    "malware", "vulnerability", "qa", "automation", "test", "tester", "testing",
    "verification", "validation", "embedded", "firmware", "architect", "it", "system",
    "systems", "network", "mobile", "ios", "android", "web", "python", "java", "c++", "c#",
    "מפתח", "מפתחת", "פיתוח", "מהנדס", "מהנדסת", "תוכנה", "סייבר", "אבטחת מידע", "נתונים",
    "דאטה", "אוטומציה", "בדיקות", "אלגוריתמים", "חוקר", "חוקרת", "מערכות מידע",
)
NON_TECH_WORDS = (
    "sales", "presales", "pre-sales", "account", "accountant", "accounting", "marketing",
    "market", "finance", "financial", "controller", "payroll", "bookkeeper", "legal",
    "counsel", "lawyer", "paralegal", "recruiter", "recruiting", "talent", "hr", "people",
    "office", "admin", "administrative", "receptionist", "customer success", "procurement",
    "buyer", "product manager", "project manager", "program manager", "designer",
    "hardware", "mechanical", "electrical", "electronics", "technician",
    "מכירות", "שיווק", "כספים", "חשבונאות", "משאבי אנוש", "גיוס", "משפטי",
)

# Experience levels, found in the title or in the board's experience level.
ENTRY_LEVEL_WORDS = (
    "junior", "jr", "student", "students", "intern", "interns", "internship",
    "entry", "graduate", "graduates", "new grad",
    "ג'וניור", "סטודנט", "סטודנטית", "סטודנטים", "מתמחה",
)
SENIOR_LEVEL_WORDS = (
    "senior", "sr", "lead", "leader", "principal", "staff", "head", "manager", "director",
    "architect", "expert", "vp", "chief", "בכיר", "בכירה", "ראש צוות", "מנהל", "מנהלת",
)
SCAN_MAX_WORKERS = 4  # job boards read at the same time
SCAN_MAX_LISTED = 40  # positions listed in one scan result
# A scan marks a position NEW if no earlier scan saw it, for this many days.
NEW_POSITION_DAYS = 7

# --- Job tracker (database.py) ---------------------------------------------

MAX_JOB_DESCRIPTION_CHARS = 50_000  # the longest posting text save_job keeps


def get_api_key() -> str:
    """Return the Anthropic API key, or raise ConfigError if it is missing."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "ANTHROPIC_API_KEY is not set.\n"
            "Copy .env.example to .env and put your API key in it."
        )
    return api_key
