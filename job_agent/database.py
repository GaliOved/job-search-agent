"""The private SQLite database: the job tracker, and what the agent remembers.

Think of a binder for the job search. Each job the user saves is a card, with
a status that moves forward: interesting, applied, interview, and finally
rejected or offer. The agent fills in a card only when the user asks, and the
status always comes from what the user said.

Tables:
- jobs: the job tracker, one row (card) per saved job. A job can come from the
  agent, from a posting the user pasted, or only from a title and a company -
  for example a job the user applied to somewhere the agent could not reach.
- status_history: every status each job had, and when (a timeline per job).
- match_analyses: every analyze_match result. The score shown for a saved job
  comes from here, so it was always computed by the code, never typed by Claude.
- seen_positions: the positions that scans have seen, to mark the new ones.
- user_companies: companies the user added to the scan (see companies.py).

sqlite3 is part of Python's standard library: the whole database is one file
(config.DB_PATH, inside private/, which git ignores), with no server to run.

Rules followed everywhere in this module:
- Parameterized queries: values go in "?" placeholders, never into the SQL
  text itself. A title like "x'); DROP TABLE jobs; --" is then stored as plain
  text, so SQL injection is impossible.
- The database enforces its own rules (NOT NULL, CHECK, UNIQUE, FOREIGN KEY),
  so even a bug in the Python code cannot store a status that does not exist.
- Every change runs in a transaction: either all of it is saved, or none of it.
"""

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

from job_agent import config

logger = logging.getLogger(__name__)

# The statuses a job can have, in the order a job search moves through them.
# The CHECK constraints in SCHEMA list the same values (a test checks that).
STATUSES = ("interesting", "applied", "interview", "rejected", "offer")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY,
    title       TEXT NOT NULL CHECK (trim(title) <> ''),
    company     TEXT NOT NULL CHECK (trim(company) <> ''),
    url         TEXT UNIQUE,  -- NULL for a job saved by name only (NULLs never clash)
    match_key   TEXT NOT NULL,  -- "title|company", lower case: finds the same job again
    location    TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',  -- the full posting text, if known
    notes       TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL
                CHECK (status IN ('interesting', 'applied', 'interview', 'rejected', 'offer')),
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS status_history (
    id         INTEGER PRIMARY KEY,
    job_id     INTEGER NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    status     TEXT NOT NULL
               CHECK (status IN ('interesting', 'applied', 'interview', 'rejected', 'offer')),
    changed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS match_analyses (
    id              INTEGER PRIMARY KEY,
    job_id          INTEGER REFERENCES jobs (id) ON DELETE SET NULL,
    job_title       TEXT NOT NULL,
    company         TEXT NOT NULL,
    url             TEXT,
    match_key       TEXT NOT NULL,
    job_description TEXT NOT NULL,
    score           INTEGER NOT NULL CHECK (score BETWEEN 1 AND 10),
    report          TEXT NOT NULL,  -- the whole analysis, as JSON
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS seen_positions (
    url           TEXT PRIMARY KEY,
    company       TEXT NOT NULL,
    title         TEXT NOT NULL,
    first_seen    TEXT NOT NULL,
    last_seen     TEXT NOT NULL,
    in_first_scan INTEGER NOT NULL CHECK (in_first_scan IN (0, 1))  -- the starting point: never new
);

CREATE TABLE IF NOT EXISTS user_companies (
    board_url TEXT PRIMARY KEY,
    name      TEXT NOT NULL CHECK (trim(name) <> ''),
    source    TEXT NOT NULL,
    added_at  TEXT NOT NULL
);
"""


class TrackerError(Exception):
    """A database problem. The message is shown to Claude (or in the CLI)."""


@dataclass(frozen=True)
class Job:
    """One saved job (a card in the tracker)."""

    id: int
    title: str
    company: str
    url: str | None
    location: str
    description: str
    notes: str
    status: str
    created_at: str
    updated_at: str
    score: int | None = None  # from the latest match analysis, if there is one
    history: tuple[tuple[str, str], ...] = ()  # (status, changed_at), oldest first


@dataclass(frozen=True)
class SaveResult:
    job: Job
    created: bool  # False: the job was already saved
    changes: tuple[str, ...] = ()  # what an existing job got, e.g. ("link", "status")


# --- Opening the database ---------------------------------------------------


def _now() -> str:
    # ISO 8601 text ("2026-12-21T10:30:00") sorts in time order, so SQL can
    # compare and sort these strings directly.
    return datetime.now().isoformat(timespec="seconds")


def match_key(title: str, company: str) -> str:
    """The same job, whatever the case or spaces: "Backend  Engineer", "pentera" -> "backend engineer|pentera"."""
    return f"{' '.join(title.casefold().split())}|{' '.join(company.casefold().split())}"


def connect() -> sqlite3.Connection:
    """Open the database file, creating it and its tables the first time."""
    path = config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.row_factory = sqlite3.Row  # read columns by name: row["title"]
        connection.execute("PRAGMA foreign_keys = ON")  # SQLite checks foreign keys only when asked
        connection.executescript(SCHEMA)
    except sqlite3.Error:
        connection.close()  # e.g. a damaged file: don't leave it open
        raise
    return connection


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    """A connection for one action. Commits at the end, or rolls everything back on an error.

    A new connection for each action keeps things simple and safe across
    threads (the scan reads boards in threads; Streamlit runs in threads).
    """
    try:
        connection = connect()
    except sqlite3.Error as error:
        raise TrackerError(f"The database {config.DB_PATH.name} could not be opened: {error}") from error
    try:
        _move_old_company_list(connection)
        with connection:  # a transaction: commit if the block ends well, roll back if not
            yield connection
    except sqlite3.Error as error:
        raise TrackerError(f"The database refused the change: {error}") from error
    finally:
        connection.close()


def _move_old_company_list(connection: sqlite3.Connection) -> None:
    """Before stage 5 the user's company list was a JSON file. Move it into the database, once."""
    path = config.OLD_USER_COMPANIES_PATH
    if not path.exists():
        return
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        rows = [(item["board_url"], item["name"], item["source"], _now()) for item in items]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        logger.warning("Could not move %s into the database, so it was left as it is: %s", path.name, error)
        return
    with connection:
        connection.executemany(
            "INSERT OR IGNORE INTO user_companies (board_url, name, source, added_at) VALUES (?, ?, ?, ?)",
            rows,
        )
    path.rename(path.with_name(path.name + ".bak"))  # keep the old file, just in case
    logger.info("Moved %d companies from %s into the database", len(rows), path.name)


# --- The job tracker -----------------------------------------------------------


def _add_note(notes: str, note: str, today: str) -> str:
    """Add a dated line to a job's notes."""
    line = f"{today[:10]}: {note.strip()}"
    return f"{notes}\n{line}" if notes else line


def _add_history(connection: sqlite3.Connection, job_id: int, status: str, when: str) -> None:
    connection.execute(
        "INSERT INTO status_history (job_id, status, changed_at) VALUES (?, ?, ?)",
        (job_id, status, when),
    )


def _find_job(
    connection: sqlite3.Connection, title: str, company: str, url: str | None
) -> sqlite3.Row | None:
    """A saved job that is the same job: the same link, or the same title and company.

    Title and company count only when one of the two has no link: a job saved
    by name, and later found with its link, is still one job. Two different
    links are two postings, even with the same title.
    """
    if url:
        row = connection.execute("SELECT * FROM jobs WHERE url = ?", (url,)).fetchone()
        if row is not None:
            return row
    for row in connection.execute(
        "SELECT * FROM jobs WHERE match_key = ? ORDER BY id", (match_key(title, company),)
    ):
        if row["url"] is None or url is None:
            return row
    return None


def _analyzed_text(connection: sqlite3.Connection, title: str, company: str, url: str | None) -> str:
    """The posting text from the latest analysis of this job, if it was analyzed."""
    row = connection.execute(
        "SELECT job_description FROM match_analyses "
        "WHERE (? IS NOT NULL AND url = ?) OR match_key = ? ORDER BY id DESC LIMIT 1",
        (url, url, match_key(title, company)),
    ).fetchone()
    return row["job_description"] if row else ""


def save_job(
    title: str,
    company: str,
    url: str | None = None,
    location: str = "",
    description: str = "",
    notes: str = "",
    status: str | None = None,
) -> SaveResult:
    """Save a job, or fill in what a saved one is missing.

    status None means: "interesting" for a new job, no change for a saved one.
    Without a description, the text of an earlier analysis of the job is used.
    """
    if status is not None and status not in STATUSES:
        raise TrackerError(f"status must be one of: {', '.join(STATUSES)}.")
    now = _now()
    with _transaction() as connection:
        row = _find_job(connection, title, company, url)
        description = description or _analyzed_text(connection, title, company, url)
        if row is None:
            cursor = connection.execute(
                "INSERT INTO jobs (title, company, url, match_key, location, description, notes, "
                "status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    title, company, url, match_key(title, company), location, description,
                    _add_note("", notes, now) if notes else "", status or "interesting", now, now,
                ),
            )
            job_id = cursor.lastrowid
            _add_history(connection, job_id, status or "interesting", now)
            return SaveResult(_load_job(connection, job_id), created=True)

        job_id = row["id"]
        changes: dict[str, str] = {}  # column -> new value (only for what changes)
        if url and row["url"] is None:
            changes["url"] = url
        if location and not row["location"]:
            changes["location"] = location
        if description and not row["description"]:
            changes["description"] = description
        if notes and notes.strip() not in row["notes"]:
            changes["notes"] = _add_note(row["notes"], notes, now)
        if status and status != row["status"]:
            changes["status"] = status
            _add_history(connection, job_id, status, now)
        if changes:
            # The column names come from the code above, never from the user;
            # the values still go in "?" placeholders.
            assignments = ", ".join(f"{column} = ?" for column in changes)
            connection.execute(
                f"UPDATE jobs SET {assignments}, updated_at = ? WHERE id = ?",
                (*changes.values(), now, job_id),
            )
        labels = {"url": "link", "description": "posting text"}
        return SaveResult(
            _load_job(connection, job_id),
            created=False,
            changes=tuple(labels.get(column, column) for column in changes),
        )


def update_status(job_id: int, status: str, note: str = "") -> tuple[Job, str]:
    """Change a saved job's status. Returns the job and its old status."""
    if status not in STATUSES:
        raise TrackerError(f"status must be one of: {', '.join(STATUSES)}.")
    now = _now()
    with _transaction() as connection:
        row = connection.execute("SELECT status, notes FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise TrackerError(
                f"There is no saved job #{job_id}. Call list_jobs to see the saved jobs and their numbers."
            )
        old_status = row["status"]
        notes = _add_note(row["notes"], note, now) if note else row["notes"]
        # The status, the notes and the history change together, or not at all.
        if status != old_status:
            _add_history(connection, job_id, status, now)
        connection.execute(
            "UPDATE jobs SET status = ?, notes = ?, updated_at = ? WHERE id = ?",
            (status, notes, now, job_id),
        )
        return _load_job(connection, job_id), old_status


def _load_job(connection: sqlite3.Connection, job_id: int) -> Job:
    row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        raise TrackerError(f"There is no saved job #{job_id}. Call list_jobs to see the saved jobs.")
    score = connection.execute(
        "SELECT score FROM match_analyses "
        "WHERE job_id = ? OR (? IS NOT NULL AND url = ?) OR match_key = ? "
        "ORDER BY id DESC LIMIT 1",
        (row["id"], row["url"], row["url"], row["match_key"]),
    ).fetchone()
    history = connection.execute(
        "SELECT status, changed_at FROM status_history WHERE job_id = ? ORDER BY id", (row["id"],)
    ).fetchall()
    return Job(
        id=row["id"],
        title=row["title"],
        company=row["company"],
        url=row["url"],
        location=row["location"],
        description=row["description"],
        notes=row["notes"],
        status=row["status"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        score=score["score"] if score else None,
        history=tuple((item["status"], item["changed_at"]) for item in history),
    )


def get_job(job_id: int) -> Job:
    with _transaction() as connection:
        return _load_job(connection, job_id)


def list_jobs(status: str | None = None, company: str | None = None) -> list[Job]:
    """Saved jobs, the latest change first, optionally by status or by part of the company name."""
    if status is not None and status not in STATUSES:
        raise TrackerError(f"status must be one of: {', '.join(STATUSES)}.")
    with _transaction() as connection:
        rows = connection.execute(
            "SELECT id FROM jobs "
            "WHERE (? IS NULL OR status = ?) AND (? IS NULL OR instr(lower(company), lower(?)) > 0) "
            "ORDER BY updated_at DESC, id DESC",
            (status, status, company, company),
        ).fetchall()
        return [_load_job(connection, row["id"]) for row in rows]


def describe_jobs(status: str | None = None, company: str | None = None) -> str:
    """The saved jobs as text, for Claude (list_jobs) and for the CLI (/jobs)."""
    jobs = list_jobs(status, company)
    if not jobs:
        if status or company:
            what = " and ".join(
                part for part in (status and f"status '{status}'", company and f"company '{company}'") if part
            )
            return f"No saved jobs with {what}."
        return "The job tracker is empty. Jobs are saved only when the user asks."
    lines = [f"Saved jobs ({len(jobs)}), the latest change first:"]
    for job in jobs:
        parts = [f"#{job.id}", job.title, job.company, job.status]
        if job.score is not None:
            parts.append(f"match {job.score}/10")
        if job.location:
            parts.append(job.location)
        parts.append(job.url or "no link")
        if not job.description:
            parts.append("no posting text")
        parts.append("history: " + ", ".join(f"{status} {when[:10]}" for status, when in job.history))
        if job.notes:
            parts.append("notes: " + job.notes.replace("\n", "; "))
        lines.append(" | ".join(parts))
    return "\n".join(lines)


# --- Match analyses -------------------------------------------------------------


def save_analysis(
    job_title: str,
    company: str,
    job_description: str,
    score: int,
    report: str,
    url: str | None = None,
    job_id: int | None = None,
) -> None:
    """Keep an analyze_match result. A saved job shows the score of its latest analysis."""
    with _transaction() as connection:
        connection.execute(
            "INSERT INTO match_analyses (job_id, job_title, company, url, match_key, job_description, "
            "score, report, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job_id, job_title, company, url, match_key(job_title, company), job_description,
                score, report, _now(),
            ),
        )


# --- Positions seen in scans ------------------------------------------------------


def record_seen(
    positions: list[tuple[str, str, str]], now: datetime | None = None
) -> tuple[set[str], bool]:
    """Remember the positions a scan saw: (company, title, url) each.

    Returns (the links of the new positions, whether this was the first scan).
    A position is new if no earlier scan saw it and it was first seen less than
    config.NEW_POSITION_DAYS days ago. The first scan only sets the starting
    point, so nothing in it is new.
    """
    now = now or datetime.now()
    stamp = now.isoformat(timespec="seconds")
    with _transaction() as connection:
        first_scan = connection.execute("SELECT count(*) FROM seen_positions").fetchone()[0] == 0
        # An "upsert": add a position seen for the first time, or only update
        # last_seen of one seen before. "excluded" is the row we tried to add.
        connection.executemany(
            "INSERT INTO seen_positions (url, company, title, first_seen, last_seen, in_first_scan) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (url) DO UPDATE SET last_seen = excluded.last_seen",
            [(url, company, title, stamp, stamp, int(first_scan)) for company, title, url in positions if url],
        )
        if first_scan:
            return set(), True
        since = (now - timedelta(days=config.NEW_POSITION_DAYS)).isoformat(timespec="seconds")
        rows = connection.execute(
            "SELECT url FROM seen_positions WHERE in_first_scan = 0 AND first_seen >= ?", (since,)
        ).fetchall()
    new = {row["url"] for row in rows}
    return {url for _, _, url in positions if url in new}, False


def saved_statuses(positions: list[tuple[str, str, str]]) -> dict[str, str]:
    """Which of these positions (company, title, url) are saved jobs: url -> status.

    A job saved with a link matches by link; a job saved by name only matches
    by title and company.
    """
    with _transaction() as connection:
        rows = connection.execute("SELECT url, match_key, status FROM jobs").fetchall()
    by_url = {row["url"]: row["status"] for row in rows if row["url"]}
    by_name = {row["match_key"]: row["status"] for row in rows if not row["url"]}
    result = {}
    for company, title, url in positions:
        status = by_url.get(url) or by_name.get(match_key(title, company))
        if status:
            result[url] = status
    return result


# --- The user's company list ----------------------------------------------------


def user_companies() -> list[tuple[str, str, str]]:
    """(name, source, board_url) of each company the user added, oldest first."""
    with _transaction() as connection:
        rows = connection.execute(
            "SELECT name, source, board_url FROM user_companies ORDER BY added_at, rowid"
        ).fetchall()
    return [(row["name"], row["source"], row["board_url"]) for row in rows]


def add_user_company(name: str, source: str, board_url: str) -> bool:
    """Add a company to the user's list. False if it was already there."""
    with _transaction() as connection:
        cursor = connection.execute(
            "INSERT OR IGNORE INTO user_companies (board_url, name, source, added_at) VALUES (?, ?, ?, ?)",
            (board_url, name, source, _now()),
        )
        return cursor.rowcount == 1


def remove_user_company(board_url: str) -> None:
    with _transaction() as connection:
        connection.execute("DELETE FROM user_companies WHERE board_url = ?", (board_url,))
