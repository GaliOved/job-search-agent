"""Tests for the SQLite database. Each test gets its own empty database (see conftest.py)."""

import sqlite3
from datetime import datetime, timedelta

import pytest

from job_agent import config, database
from job_agent.database import STATUSES, TrackerError

POSTING = "https://job-boards.greenhouse.io/example/jobs/1"
TEXT = "We are looking for a backend developer with Python and SQL. " * 3


def status_of(job_id):
    return database.get_job(job_id).status


# --- The database enforces its own rules ------------------------------------------


def test_the_database_itself_accepts_only_the_five_statuses():
    connection = database.connect()
    for status in STATUSES:
        connection.execute(
            "INSERT INTO jobs (title, company, match_key, status, created_at, updated_at) "
            "VALUES ('Dev', 'X', 'dev|x', ?, 'now', 'now')",
            (status,),
        )
    # Even a bug that skips the Python check cannot store another status.
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        connection.execute(
            "INSERT INTO jobs (title, company, match_key, status, created_at, updated_at) "
            "VALUES ('Dev', 'X', 'dev|x', 'hired', 'now', 'now')"
        )
    connection.close()


def test_a_title_that_looks_like_sql_is_stored_as_plain_text():
    title = "Dev'); DROP TABLE jobs; --"

    result = database.save_job(title, "Example")

    assert database.get_job(result.job.id).title == title
    assert len(database.list_jobs()) == 1  # the table is still there


def test_a_change_that_fails_half_way_is_not_saved(monkeypatch):
    # Saving a job writes two rows: the job, and its first status in the history.
    # If the second write fails, the transaction rolls back the first one too.
    def broken_history(*args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(database, "_add_history", broken_history)

    with pytest.raises(TrackerError, match="refused the change"):
        database.save_job("Backend Developer", "Example")
    monkeypatch.undo()
    assert database.list_jobs() == []


def test_a_damaged_database_file_is_a_clear_error():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.DB_PATH.write_text("this is not a database")

    with pytest.raises(TrackerError, match="could not be opened"):
        database.list_jobs()


# --- Saving jobs --------------------------------------------------------------------


def test_a_job_saved_by_name_only_with_the_status_the_user_said():
    result = database.save_job("Backend Developer", "Example", status="applied")

    job = result.job
    assert result.created
    assert (job.url, job.description, job.status) == (None, "", "applied")
    assert [status for status, _ in job.history] == ["applied"]


def test_a_new_job_starts_as_interesting():
    assert database.save_job("Backend Developer", "Example").job.status == "interesting"


def test_the_same_link_is_saved_once_and_fills_in_what_was_missing():
    first = database.save_job("Backend Developer", "Example", url=POSTING)

    second = database.save_job("Backend Developer", "Example", url=POSTING, location="Haifa", description=TEXT)

    assert not second.created
    assert second.job.id == first.job.id
    assert set(second.changes) == {"location", "posting text"}
    assert len(database.list_jobs()) == 1


def test_a_job_saved_by_name_gets_its_link_later():
    by_name = database.save_job("Backend Developer", "Example", status="applied")

    with_link = database.save_job("backend  developer", "EXAMPLE", url=POSTING)

    assert with_link.job.id == by_name.job.id
    assert with_link.job.url == POSTING
    assert with_link.job.status == "applied"  # saving again keeps the status
    assert len(database.list_jobs()) == 1


def test_two_links_with_the_same_title_are_two_jobs():
    database.save_job("Backend Developer", "Example", url=POSTING)
    database.save_job("Backend Developer", "Example", url=POSTING.replace("/1", "/2"))
    assert len(database.list_jobs()) == 2


def test_saving_a_saved_job_with_a_status_changes_it():
    job = database.save_job("Backend Developer", "Example").job

    result = database.save_job("Backend Developer", "Example", status="applied")

    assert result.changes == ("status",)
    assert [status for status, _ in result.job.history] == ["interesting", "applied"]
    assert status_of(job.id) == "applied"


def test_notes_are_dated_and_added_not_replaced():
    job = database.save_job("Backend Developer", "Example", notes="Referred by Dana").job
    database.save_job("Backend Developer", "Example", notes="Recruiter called")

    notes = database.get_job(job.id).notes.splitlines()

    assert [line.split(": ", 1)[1] for line in notes] == ["Referred by Dana", "Recruiter called"]
    assert notes[0][:4].isdigit()  # starts with the date


def test_an_unknown_status_is_refused():
    with pytest.raises(TrackerError, match="status must be one of"):
        database.save_job("Backend Developer", "Example", status="hired")


# --- Changing a status --------------------------------------------------------------


def test_update_status_keeps_a_history_and_a_note():
    job = database.save_job("Backend Developer", "Example", status="applied").job

    updated, old = database.update_status(job.id, "interview", "Interview on Jan 5")

    assert old == "applied"
    assert [status for status, _ in updated.history] == ["applied", "interview"]
    assert updated.notes.endswith("Interview on Jan 5")


def test_update_status_to_the_same_status_adds_no_history():
    job = database.save_job("Backend Developer", "Example", status="applied").job
    updated, old = database.update_status(job.id, "applied")
    assert old == "applied"
    assert len(updated.history) == 1


def test_update_status_of_a_job_that_does_not_exist():
    with pytest.raises(TrackerError, match="no saved job #99"):
        database.update_status(99, "applied")


# --- Listing jobs -------------------------------------------------------------------


def test_list_jobs_by_status_and_by_company():
    database.save_job("Backend Developer", "Example", status="applied")
    database.save_job("QA Engineer", "Other Ltd")

    assert [job.title for job in database.list_jobs(status="applied")] == ["Backend Developer"]
    assert [job.title for job in database.list_jobs(company="other")] == ["QA Engineer"]


def test_describe_jobs_shows_what_the_user_needs():
    database.save_job("Backend Developer", "Example", status="applied", notes="Referred by Dana")

    text = database.describe_jobs()

    assert "#1 | Backend Developer | Example | applied | no link | no posting text" in text
    assert "history: applied " in text
    assert "Referred by Dana" in text


def test_describe_an_empty_tracker():
    assert "The job tracker is empty" in database.describe_jobs()
    assert "No saved jobs with status 'offer'" in database.describe_jobs(status="offer")


# --- Scores come from the saved analyses ----------------------------------------------


def test_a_saved_job_shows_the_score_of_its_latest_analysis():
    database.save_analysis("Backend Developer", "Example", TEXT, 5, "{}", url=POSTING)
    database.save_analysis("Backend Developer", "Example", TEXT, 8, "{}", url=POSTING)

    job = database.save_job("Backend Developer", "Example", url=POSTING).job

    assert job.score == 8
    assert "match 8/10" in database.describe_jobs()


def test_a_job_without_a_link_gets_the_score_by_title_and_company():
    database.save_analysis("Backend Developer", "Example", TEXT, 7, "{}")
    assert database.save_job("backend developer", "example").job.score == 7


def test_saving_an_analyzed_job_keeps_the_text_of_the_analysis():
    database.save_analysis("Backend Developer", "Example", TEXT, 7, "{}")
    assert database.save_job("Backend Developer", "Example").job.description == TEXT


def test_the_database_refuses_a_score_outside_1_to_10():
    with pytest.raises(TrackerError):
        database.save_analysis("Backend Developer", "Example", TEXT, 11, "{}")


# --- Positions seen in scans -------------------------------------------------------------

DAY = datetime(2026, 12, 21, 9, 0)


def seen(*numbers):
    return [("Example", f"Job {n}", f"https://job-boards.greenhouse.io/example/jobs/{n}") for n in numbers]


def test_the_first_scan_sets_the_starting_point():
    assert database.record_seen(seen(1, 2), now=DAY) == (set(), True)


def test_a_position_first_seen_after_the_first_scan_is_new_for_a_few_days():
    database.record_seen(seen(1), now=DAY)
    new, first = database.record_seen(seen(1, 2), now=DAY + timedelta(days=1))
    assert (new, first) == ({seen(2)[0][2]}, False)

    # Seen again the same week: still new. Weeks later: not new any more.
    assert database.record_seen(seen(1, 2), now=DAY + timedelta(days=3))[0] == {seen(2)[0][2]}
    later = DAY + timedelta(days=config.NEW_POSITION_DAYS + 2)
    assert database.record_seen(seen(1, 2), now=later)[0] == set()


def test_saved_statuses_match_by_link_and_by_name():
    database.save_job("Job 1", "Example", url=seen(1)[0][2], status="interview")
    database.save_job("JOB 2", "example")

    assert database.saved_statuses(seen(1, 2, 3)) == {seen(1)[0][2]: "interview", seen(2)[0][2]: "interesting"}
