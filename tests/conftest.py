"""Shared test fixtures."""

import logging
from types import SimpleNamespace

import pytest

from job_agent import config, job_boards


@pytest.fixture(autouse=True)
def private_db(tmp_path, monkeypatch):
    """Every test gets its own empty database, so no test ever touches the real one in private/."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "private" / "test.db")
    monkeypatch.setattr(config, "OLD_USER_COMPANIES_PATH", tmp_path / "private" / "companies.json")
    monkeypatch.setattr(config, "LOG_PATH", tmp_path / "private" / "agent.log")
    monkeypatch.setattr(config, "CV_PATH", config.CV_PATH)  # demo mode changes it: put it back after


@pytest.fixture(autouse=True)
def clean_logging():
    """The app's setup_logging adds handlers to the "job_agent" logger. Remove them after each test,
    so one test's log file is never written by the next one."""
    logger = logging.getLogger("job_agent")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    for handler in logger.handlers:
        if handler not in handlers:
            handler.close()
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


@pytest.fixture
def web(monkeypatch):
    """Fake internet: `web.pages[url] = (status, body)`. Unknown URLs answer 404."""
    pages, calls = {}, []

    def fake_http_get(url):
        calls.append(url)
        answer = pages.get(url, (404, ""))
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(job_boards, "_http_get", fake_http_get)
    monkeypatch.setattr(job_boards, "_robots_cache", {})
    return SimpleNamespace(pages=pages, calls=calls)
