"""Logging setup: every agent step goes to the console and to private/agent.log.

The modules log with logging.getLogger(__name__), so their loggers are named
"job_agent.agent", "job_agent.tools", ... and all pass through the "job_agent"
logger configured here.
"""

import logging

from job_agent import config


def setup_logging(console: bool = True) -> None:
    """Send the app's log messages to the log file and, optionally, the console.

    The file gets everything (DEBUG and up, with timestamps); the console gets
    the short step-by-step view (INFO and up). Safe to call more than once.
    """
    logger = logging.getLogger("job_agent")
    if logger.handlers:  # already set up
        return
    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # don't pass messages on to the root logger too

    config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(config.LOG_PATH, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    logger.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter("  [agent] %(message)s"))
        logger.addHandler(console_handler)
