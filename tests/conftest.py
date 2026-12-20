"""Shared test fixtures."""

from types import SimpleNamespace

import pytest

from job_agent import job_boards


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
