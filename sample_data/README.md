# Sample data

Fake CVs of fictional people, for tests and demos. None of them is a real person.

| File | Who | Level |
|---|---|---|
| `sample_cv.pdf` / `sample_cv.txt` | Noa, third-year CS student: Python, backend, QA | entry |
| `sample_cv_senior_backend.txt` | Daniel, backend engineer, 8 years, led a team | senior |
| `sample_cv_security_researcher.txt` | Maya, security researcher, 4 years | mid |
| `sample_cv_data_engineer.txt` | Yoni, data engineer, 3 years, before that a DBA | mid |

## Checking the agent's choices with real runs

The offline tests cannot check what Claude decides, such as which experience level
and which role areas it picks from a CV. That needs real API runs, so they are done
by hand, a few at a time, to save API credit (about 1.5 cents per run).

For each CV, run the CLI with it and ask for jobs that fit the CV:

```bash
CV_PATH=sample_data/sample_cv_senior_backend.txt DB_PATH=private/demo.db python -m job_agent.cli
# then type: find me jobs that fit my CV
```

`DB_PATH=private/demo.db` keeps the demo's jobs out of the real job tracker.

What a good run shows:

| CV | `scan_companies` level | `title_words` (broad areas, never languages or tools) |
|---|---|---|
| Noa | `entry` | e.g. backend, software, QA |
| Daniel | `senior` | e.g. backend, platform |
| Maya | `mid` (or `senior`) | e.g. security, research |
| Yoni | `mid` | e.g. data, database |

In every run:

- The CV is read first (`read_cv`), and no language or tool (Python, Java, Spark...)
  is used as a title word.
- Only positions known to be open are listed as open. Search results that were not
  checked are listed apart, marked "not checked".
- No position from the company scan is left out or flagged for its date.
