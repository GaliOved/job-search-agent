"""Demo mode: replay one recorded conversation, with no API key and no cost.

Like a flight simulator replaying a recorded flight: the cockpit is real (the
agent loop, the tools, the safety limits, the step log, the database), and only
the world outside the window comes from the recording.

The recording (sample_data/demo_recording.json) holds the two things that come
from outside this computer:
- Claude's answers, in order: the agent loop's API calls and analyze_match's.
- What the job boards returned, already read, by link. (Positions outside
  Israel are left out, to keep the file small; the app leaves them out anyway.)
Everything else runs for real, with the fake CV from sample_data/ and a fresh
database in a temporary folder. The user's own CV, database and log are never
read or changed, and nothing goes online.

    python -m job_agent.cli --demo       # the demo in the CLI
    streamlit run app.py -- --demo       # the demo in the web app
    python -m job_agent.demo record      # record it again (calls the real API)

The demo answers only the recorded questions, in their order: Claude's answers
fit those questions and nothing else.
"""

import argparse
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import anthropic
from anthropic.types import Message, ParsedMessage
from pydantic import BaseModel

from job_agent import config, job_boards
from job_agent.agent import AgentStop, run_agent
from job_agent.job_boards import CompanyPositions, JobBoardError, JobPosting, PositionSummary, ReadResult
from job_agent.logs import setup_logging
from job_agent.tools import display_path

RECORDING_PATH = config.PROJECT_ROOT / "sample_data" / "demo_recording.json"
DEMO_CV_PATH = config.PROJECT_ROOT / "sample_data" / "sample_cv.pdf"

# The demo conversation. It shows the main features in order: reading the CV,
# scanning the job boards, saving a job, ranking the match, updating a status.
QUESTIONS = [
    "Read my CV and find open positions that fit me.",
    "Save the one that fits me best to my job tracker.",
    "How well does it match my CV?",
    "I applied to it today. Please update my tracker.",
]

RECORD_COST_ESTIMATE = "about $0.02"


class DemoError(Exception):
    """The recording is missing, or does not fit what the code asks for."""


# --- Claude's answers -------------------------------------------------------------------


class _RecordingMessages:
    """client.messages of a real client, keeping a copy of every answer."""

    def __init__(self, messages: Any, calls: list[dict]) -> None:
        self._messages = messages
        self._calls = calls

    def create(self, **request: Any) -> Message:
        response = self._messages.create(**request)
        self._calls.append({"call": "create", "response": response.to_dict(mode="json")})
        return response

    def parse(self, **request: Any) -> ParsedMessage:
        response = self._messages.parse(**request)
        self._calls.append({"call": "parse", "response": response.to_dict(mode="json")})
        return response


class RecordingClient:
    """Works like the real client (it is one, underneath) and records Claude's answers."""

    def __init__(self, client: anthropic.Anthropic, calls: list[dict]) -> None:
        self.messages = _RecordingMessages(client.messages, calls)


class _ReplayMessages:
    def __init__(self, calls: list[dict]) -> None:
        self._calls = calls
        self._next = 0

    def _take(self, call: str) -> dict:
        if self._next >= len(self._calls):
            raise DemoError("The recording has no more answers from Claude.")
        recorded = self._calls[self._next]
        if recorded["call"] != call:
            raise DemoError(
                f"The code asked Claude with messages.{call}(), but the recording has "
                f"messages.{recorded['call']}() here. Record the demo again."
            )
        self._next += 1
        return recorded["response"]

    def create(self, **request: Any) -> Message:
        return Message.model_validate(self._take("create"))

    def parse(self, *, output_format: type[BaseModel], **request: Any) -> ParsedMessage:
        response = ParsedMessage[output_format].model_validate(self._take("parse"))
        # The parsed object is not part of the saved answer: rebuild it from the
        # answer's JSON text, as the real SDK does.
        if response.stop_reason != "refusal":
            for block in response.content:
                if block.type == "text":
                    block.parsed_output = output_format.model_validate_json(block.text)
        return response


class ReplayClient:
    """Answers like the real client, from the recording, in order. Never goes online."""

    def __init__(self, calls: list[dict]) -> None:
        self.messages = _ReplayMessages(calls)


# --- What the job boards returned ----------------------------------------------------------


def _board_to_json(board: CompanyPositions) -> dict:
    return {
        "source": board.source,
        "company": board.company,
        "url": board.url,
        "positions": [position._asdict() for position in board.positions if position.in_country is not False],
    }


def _board_from_json(data: dict) -> CompanyPositions:
    positions = [PositionSummary(**position) for position in data["positions"]]
    return CompanyPositions(data["source"], data["company"], data["url"], positions)


def board_data_to_json(result: ReadResult) -> dict:
    """A job board result as plain JSON data."""
    if isinstance(result, CompanyPositions):
        return {"company_page": _board_to_json(result)}
    posting = asdict(result)
    if result.company_positions is not None:
        posting["company_positions"] = _board_to_json(result.company_positions)
    return {"posting": posting}


def board_data_from_json(data: dict) -> ReadResult:
    """The opposite of board_data_to_json. A recorded failure is raised again."""
    if "error" in data:
        raise JobBoardError(data["error"])
    if "company_page" in data:
        return _board_from_json(data["company_page"])
    posting = dict(data["posting"])
    posting["sections"] = [tuple(section) for section in posting["sections"]]
    if posting["company_positions"] is not None:
        posting["company_positions"] = _board_from_json(posting["company_positions"])
    return JobPosting(**posting)


def _recording_boards(read: Callable[[str], ReadResult], boards: dict[str, dict]) -> Callable[[str], ReadResult]:
    def read_and_record(url: str) -> ReadResult:
        try:
            result = read(url)
        except JobBoardError as error:
            boards[url] = {"error": str(error)}
            raise
        boards[url] = board_data_to_json(result)
        return result

    return read_and_record


def _replay_boards(boards: dict[str, dict]) -> Callable[[str], ReadResult]:
    def read_from_recording(url: str) -> ReadResult:
        if url not in boards:
            raise JobBoardError("This page is not in the demo recording (the demo does not go online).")
        return board_data_from_json(boards[url])

    return read_from_recording


def _offline(url: str) -> tuple[int, str]:
    raise JobBoardError("The demo does not go online: only the recorded job boards can be read.")


# --- The demo world --------------------------------------------------------------------------


def _new_folder() -> Path:
    return Path(tempfile.mkdtemp(prefix="job-agent-demo-"))


def _use_demo_files() -> Path:
    """Use the fake CV, and a new temporary folder for the database and the log."""
    folder = _new_folder()
    config.CV_PATH = DEMO_CV_PATH
    config.DB_PATH = folder / "demo.db"
    config.OLD_USER_COMPANIES_PATH = folder / "companies.json"  # never the user's old list
    config.LOG_PATH = folder / "agent.log"
    return folder


def load_recording(path: Path | None = None) -> dict:
    path = path or RECORDING_PATH  # looked up now, not when Python read this file
    try:
        recording = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DemoError(
            f"There is no demo recording ({display_path(path)}). "
            "Record one with: python -m job_agent.demo record"
        ) from None
    except (OSError, ValueError) as error:
        raise DemoError(f"The demo recording could not be read: {error}") from error
    if not all(key in recording for key in ("questions", "claude", "boards")):
        raise DemoError("The demo recording is missing parts. Record it again.")
    return recording


def use_recorded_boards(recording: dict) -> None:
    """Read job boards from the recording only. Anything else that would go online fails clearly."""
    job_boards.read_posting = _replay_boards(recording["boards"])
    job_boards._http_get = _offline


class Demo:
    """One run of the demo conversation: its questions, and a client that replays Claude.

    It has its own temporary folder, so restarting it can only ever empty the
    demo database, never the user's.
    """

    def __init__(self, recording: dict) -> None:
        self.recording = recording
        self.questions: list[str] = recording["questions"]
        self.folder = _use_demo_files()
        self.restart()

    def restart(self) -> None:
        """Start again from the first question, with an empty database."""
        config.DB_PATH = self.folder / "demo.db"
        config.DB_PATH.unlink(missing_ok=True)
        self.client = ReplayClient(self.recording["claude"])
        self.asked = 0

    def next_question(self) -> str | None:
        return self.questions[self.asked] if self.asked < len(self.questions) else None

    def take_question(self) -> str:
        question = self.next_question()
        if question is None:
            raise DemoError("The demo is over: there are no more recorded questions.")
        self.asked += 1
        return question


def start(path: Path | None = None) -> Demo:
    """Switch this program to demo mode: fake CV, temporary database, recorded job boards."""
    recording = load_recording(path)
    use_recorded_boards(recording)
    return Demo(recording)


# --- Recording ---------------------------------------------------------------------------------


def record(client: anthropic.Anthropic, path: Path | None = None) -> None:
    """Ask the demo questions for real, and save what came from outside."""
    path = path or RECORDING_PATH
    calls: list[dict] = []
    boards: dict[str, dict] = {}
    job_boards.read_posting = _recording_boards(job_boards.read_posting, boards)
    _use_demo_files()
    setup_logging()  # show every step while recording
    recorder = RecordingClient(client, calls)
    messages: list = []
    cost = 0.0

    for question in QUESTIONS:
        print(f"\nYou: {question}")
        result = run_agent(recorder, messages, question)  # type: ignore[arg-type]
        print(f"\nClaude: {result.text}")
        if result.stop != AgentStop.DONE:
            raise DemoError(f"The question stopped early ({result.notice}). Nothing was saved.")
        cost += result.cost_usd or 0.0

    recording = {
        "about": "Demo mode replays this conversation (see job_agent/demo.py). "
        "The CV is fake; the job boards are a snapshot of their public data.",
        "recorded_on": date.today().isoformat(),
        "model": config.MODEL,
        "questions": QUESTIONS,
        "claude": calls,
        "boards": boards,
    }
    path.write_text(json.dumps(recording, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"\nSaved {display_path(path)}: {len(calls)} answers from Claude, "
        f"{len(boards)} job board pages. Recording cost ~${cost:.4f}."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m job_agent.demo", description="Demo mode tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    record_command = commands.add_parser("record", help="record the demo again (calls the real Claude API)")
    record_command.add_argument("--yes", action="store_true", help="do not ask before calling the API")
    args = parser.parse_args(argv)

    if args.command == "record":
        try:
            client = anthropic.Anthropic(api_key=config.get_api_key())
        except config.ConfigError as error:
            raise SystemExit(f"[config error] {error}") from None
        if not args.yes:
            answer = input(
                f"This calls the real Claude API ({config.MODEL}): {len(QUESTIONS)} questions, "
                f"{RECORD_COST_ESTIMATE}. Go on? [y/N] "
            )
            if answer.strip().lower() not in ("y", "yes"):
                print("Nothing was recorded.")
                return
        try:
            record(client)
        except (DemoError, anthropic.APIError) as error:
            raise SystemExit(f"[error] {error}") from None


if __name__ == "__main__":
    main()
