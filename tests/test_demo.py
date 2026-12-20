"""Tests for demo mode: recording a conversation and replaying it. No API calls.

The tests record a small scripted conversation with a fake Claude and fake job
boards, and replay it in the CLI and the web app. The last test replays the real
recording in sample_data/, so a change in the code that breaks it is caught.
"""

import json
import sys

import pytest
from anthropic.types import Message, ParsedMessage, TextBlock, ThinkingBlock, ToolUseBlock, Usage
from streamlit.testing.v1 import AppTest

from job_agent import cli, companies, config, database, demo, job_boards, web
from job_agent.agent import AgentStop, run_agent
from job_agent.job_boards import CompanyPositions, JobBoardError, JobPosting, PositionSummary
from job_agent.matching import MatchAnalysis, RequirementCheck

BOARD = "https://www.comeet.com/jobs/example/AA.000"
POSTING = "https://www.comeet.com/jobs/example/AA.000/junior-developer/11.111"
POSTING_TEXT = "We are looking for a junior developer with Python, SQL and Git. Students are welcome."

ANALYSIS = MatchAnalysis(
    requirements=[
        RequirementCheck(requirement="Python", importance="required", status="met", evidence="Python (advanced)"),
        RequirementCheck(requirement="Docker", importance="advantage", status="missing", evidence=""),
    ],
    summary="Strong Python; no Docker.",
    what_to_emphasize=["Library Management API project"],
)


def answer(*blocks, stop_reason="end_turn"):
    return Message(
        id="msg_demo", type="message", role="assistant", model=config.MODEL, content=list(blocks),
        stop_reason=stop_reason, stop_sequence=None, usage=Usage(input_tokens=1000, output_tokens=50),
    )


def text(value):
    return TextBlock(type="text", text=value)


def tool(block_id, name, **tool_input):
    return answer(ToolUseBlock(type="tool_use", id=block_id, name=name, input=tool_input), stop_reason="tool_use")


def parsed_answer(analysis):
    """What client.messages.parse() returns: the answer, with its JSON already parsed."""
    response = ParsedMessage[MatchAnalysis].model_validate(answer(text(analysis.model_dump_json())).to_dict())
    response.content[0].parsed_output = analysis
    return response


# Claude's side of the scripted demo conversation, one list per question.
SCRIPT = [
    [tool("t1", "scan_companies", level="entry"), answer(text("I found one position: Junior Developer at Example."))],
    [tool("t2", "save_job", title="Junior Developer", company="Example", url=POSTING),
     answer(text("Saved it as job #1."))],
    [tool("t3", "analyze_match", job_title="Junior Developer", company="Example", job_id=1),
     parsed_answer(ANALYSIS), answer(text("A good match: 7/10."))],
    [tool("t4", "update_status", job_id=1, status="applied"), answer(text("Done: job #1 is now 'applied'."))],
]
FINAL_ANSWERS = [question[-1].content[0].text for question in SCRIPT]


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)

    def create(self, **request):
        return self.responses.pop(0)

    parse = create


class FakeClient:
    def __init__(self, responses):
        self.messages = FakeMessages(responses)


def fake_read_posting(url):
    if url == BOARD:
        return CompanyPositions("Comeet", "Example", BOARD, [
            PositionSummary("Junior Developer", "Tel Aviv", "Entry-level", "2026-12-20", POSTING, True),
            PositionSummary("Junior Developer", "Berlin", "Entry-level", "2026-12-20", POSTING + "-de", False),
        ])
    if url == POSTING:
        return JobPosting(
            "Comeet", POSTING, True, "Junior Developer", "Example", "Tel Aviv", "Entry-level", "2026-12-20",
            sections=[("Description", POSTING_TEXT)], in_country=True,
        )
    raise JobBoardError("not found")


@pytest.fixture(autouse=True)
def restore_boards(monkeypatch):
    """Demo mode replaces the job board readers: put the real ones back after each test.
    (conftest.py does the same for the file paths in config.)"""
    for name in ("read_posting", "_http_get"):
        monkeypatch.setattr(job_boards, name, getattr(job_boards, name))


@pytest.fixture
def demo_folders(monkeypatch, tmp_path):
    """The demo's temporary folders go in tmp_path. No API key: the demo never needs one."""
    folders = iter(tmp_path / f"demo-{number}" for number in range(100))

    def new_folder():
        folder = next(folders)
        folder.mkdir()
        return folder

    monkeypatch.setattr(demo, "_new_folder", new_folder)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def demo_world(demo_folders, monkeypatch, tmp_path):
    """A company list with one company, and a recording file in tmp_path."""
    company_list = tmp_path / "companies.json"
    company_list.write_text(json.dumps([{"name": "Example", "source": "Comeet", "board_url": BOARD}]))
    monkeypatch.setattr(companies, "DEFAULT_COMPANIES_PATH", company_list)
    monkeypatch.setattr(demo, "RECORDING_PATH", tmp_path / "demo_recording.json")
    return tmp_path


@pytest.fixture
def recording(demo_world, monkeypatch):
    """Record the scripted conversation, as `python -m job_agent.demo record` would."""
    monkeypatch.setattr(job_boards, "read_posting", fake_read_posting)
    demo.record(FakeClient([response for question in SCRIPT for response in question]))
    # Back to a normal program: the replay must not depend on anything the recording left set.
    monkeypatch.setattr(job_boards, "read_posting", lambda url: pytest.fail("the demo went online"))
    return demo.RECORDING_PATH


# --- The recording ------------------------------------------------------------------------------


def test_the_recording_holds_claudes_answers_and_the_boards(recording):
    data = json.loads(recording.read_text(encoding="utf-8"))
    assert data["questions"] == demo.QUESTIONS
    assert [call["call"] for call in data["claude"]] == [
        "create", "create", "create", "create", "create", "parse", "create", "create", "create",
    ]
    assert set(data["boards"]) == {BOARD, POSTING}
    # Positions outside Israel are left out: the app leaves them out anyway.
    assert [p["location"] for p in data["boards"][BOARD]["company_page"]["positions"]] == ["Tel Aviv"]


def test_recording_never_touches_the_users_files(recording):
    assert config.DB_PATH.parent.name.startswith("demo-")
    assert config.CV_PATH == demo.DEMO_CV_PATH


def test_an_answer_replays_exactly():
    original = answer(
        ThinkingBlock(type="thinking", thinking="", signature="sig"),
        text("Hello"),
        ToolUseBlock(type="tool_use", id="t1", name="read_cv", input={}),
        stop_reason="tool_use",
    )
    calls = []
    demo.RecordingClient(FakeClient([original]), calls).messages.create(model="x")
    replayed = demo.ReplayClient(json.loads(json.dumps(calls))).messages.create(model="x")
    assert replayed == original


def test_a_parsed_answer_gets_its_parsed_object_back():
    calls = []
    demo.RecordingClient(FakeClient([parsed_answer(ANALYSIS)]), calls).messages.parse(model="x")
    replayed = demo.ReplayClient(json.loads(json.dumps(calls))).messages.parse(output_format=MatchAnalysis)
    assert replayed.parsed_output == ANALYSIS


def test_a_replay_that_does_not_fit_is_a_clear_error():
    client = demo.ReplayClient([{"call": "create", "response": answer(text("Hi")).to_dict()}])
    with pytest.raises(demo.DemoError, match="Record the demo again"):
        client.messages.parse(output_format=MatchAnalysis)
    client.messages.create()
    with pytest.raises(demo.DemoError, match="no more answers"):
        client.messages.create()


@pytest.mark.parametrize("url", [BOARD, POSTING])
def test_board_data_round_trip(url):
    data = json.loads(json.dumps(demo.board_data_to_json(fake_read_posting(url))))
    replayed = demo.board_data_from_json(data)
    expected = fake_read_posting(url)
    if isinstance(expected, CompanyPositions):
        expected.positions = [p for p in expected.positions if p.in_country is not False]
    assert replayed == expected


def test_a_closed_posting_keeps_the_companys_other_positions():
    closed = JobPosting("Comeet", POSTING, False, company="Example", company_positions=fake_read_posting(BOARD))
    replayed = demo.board_data_from_json(json.loads(json.dumps(demo.board_data_to_json(closed))))
    assert not replayed.is_open
    assert [p.title for p in replayed.company_positions.positions] == ["Junior Developer"]


def test_recorded_and_unknown_pages_in_replay():
    demo.use_recorded_boards({"boards": {BOARD: {"error": "its job board was not found"}}})
    with pytest.raises(JobBoardError, match="not found"):
        job_boards.read_posting(BOARD)
    with pytest.raises(JobBoardError, match="not in the demo recording"):
        job_boards.read_posting(POSTING)
    with pytest.raises(JobBoardError, match="does not go online"):
        job_boards._http_get("https://boards-api.greenhouse.io/v1/boards/x/jobs")


def test_a_missing_or_broken_recording(tmp_path):
    with pytest.raises(demo.DemoError, match="python -m job_agent.demo record"):
        demo.load_recording(tmp_path / "none.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    with pytest.raises(demo.DemoError, match="could not be read"):
        demo.load_recording(broken)
    broken.write_text("{}")
    with pytest.raises(demo.DemoError, match="missing parts"):
        demo.load_recording(broken)


def test_record_asks_before_calling_the_api(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-never-sent")
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    monkeypatch.setattr(demo, "record", lambda client: pytest.fail("the API was called"))
    demo.main(["record"])
    assert "Nothing was recorded." in capsys.readouterr().out


def test_record_needs_an_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        demo.main(["record", "--yes"])


# --- Replay in the CLI ----------------------------------------------------------------------------


def run_cli_demo(monkeypatch, *lines):
    typed = iter(lines)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))
    cli.main(["--demo"])


def test_the_cli_demo_replays_the_conversation(recording, monkeypatch, capsys):
    run_cli_demo(monkeypatch, "", "", "", "", "/jobs", "/exit")

    output = capsys.readouterr().out
    for final_answer in FINAL_ANSWERS:
        assert f"Claude: {final_answer}" in output
    assert "this replay is free" in output
    job = database.get_job(1)  # the tools ran for real, on the demo database
    assert (job.title, job.status, job.score) == ("Junior Developer", "applied", 7)
    assert job.description.endswith(POSTING_TEXT)
    assert config.DB_PATH.parent.name.startswith("demo-")


def test_the_cli_demo_answers_only_its_questions(recording, monkeypatch, capsys):
    run_cli_demo(monkeypatch, "Find me a job in Paris", "", "", "", "", "Thanks!", "/exit")

    output = capsys.readouterr().out
    assert "The demo answers only its recorded questions" in output
    assert "The demo is over" in output
    assert output.count("Claude:") == 4


def test_reset_starts_the_demo_again_with_an_empty_database(recording, monkeypatch, capsys):
    run_cli_demo(monkeypatch, "", "", "/reset", "", "", "", "", "/exit")

    output = capsys.readouterr().out
    assert "Started the demo again, with an empty database." in output
    assert output.count(f"Claude: {FINAL_ANSWERS[0]}") == 2
    assert [job.id for job in database.list_jobs()] == [1]  # saved once, after the reset


def test_the_cli_demo_without_a_recording(demo_world, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        cli.run_chat(demo_mode=True)
    assert "There is no demo recording" in capsys.readouterr().out


# --- Replay in the web app ------------------------------------------------------------------------


def test_the_web_demo_replays_the_conversation(recording, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["app.py", "--demo"])
    web._demo_recording.clear()
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=30)
    app.run()
    assert "Demo mode" in app.info[0].value
    assert app.chat_input[0].disabled

    for _ in demo.QUESTIONS:
        app.button(key="demo_next").click().run()
    web._demo_recording.clear()

    assert not app.exception
    assert [message.markdown[0].value for message in app.chat_message[1::2]] == FINAL_ANSWERS
    assert "The demo is over" in app.success[0].value
    assert "Spent in this session: ~\\$0.0000" in [caption.value for caption in app.sidebar.caption]

    app.sidebar.radio[0].set_value("Job tracker").run()
    assert app.dataframe[0].value["Status"].tolist() == ["applied"]


# --- The real recording -----------------------------------------------------------------------------


@pytest.mark.skipif(not demo.RECORDING_PATH.exists(), reason="no demo recording yet")
def test_the_real_recording_still_replays(demo_folders):
    """The code and the recording must fit: Claude's recorded tool calls must still run."""
    show = demo.start()
    messages = []
    for question in show.questions:
        result = run_agent(show.client, messages, show.take_question())
        assert result.stop == AgentStop.DONE, result.notice
        assert result.text
    assert [job.status for job in database.list_jobs()] == ["applied"]
