"""SQLite storage for runs, per-case results and named baselines."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "results" / "results.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    label         TEXT,
    model         TEXT NOT NULL,
    effort        TEXT,
    prompt_path   TEXT,
    prompt_hash   TEXT,
    repeats       INTEGER NOT NULL,
    n_cases       INTEGER NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    run_id        INTEGER NOT NULL REFERENCES runs(id),
    case_id       TEXT NOT NULL,
    category      TEXT,
    repeat_idx    INTEGER NOT NULL,
    passed        INTEGER NOT NULL,
    score         REAL NOT NULL,
    tools_ok      INTEGER, args_ok INTEGER, answer_ok INTEGER,
    reasons       TEXT,          -- JSON list
    tool_calls    TEXT,          -- JSON list of {name, input, is_error}
    final_text    TEXT,
    stop_reason   TEXT,
    error         TEXT,
    served_by     TEXT,
    fallback_used INTEGER,
    input_tokens  INTEGER, output_tokens INTEGER, latency_s REAL,
    PRIMARY KEY (run_id, case_id, repeat_idx)
);
CREATE TABLE IF NOT EXISTS baselines (
    name          TEXT PRIMARY KEY,
    run_id        INTEGER NOT NULL REFERENCES runs(id),
    set_at        TEXT NOT NULL
);
"""


@contextmanager
def connect(db_path: str | Path = DEFAULT_DB):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_run(conn, *, label, model, effort, prompt_path, prompt_hash, repeats, n_cases) -> int:
    cur = conn.execute(
        "INSERT INTO runs (label, model, effort, prompt_path, prompt_hash, repeats, n_cases, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (label, model, effort, str(prompt_path), prompt_hash, repeats, n_cases, _now()))
    conn.commit()
    return cur.lastrowid


def save_result(conn, run_id: int, case: dict, repeat_idx: int, run: dict, grade: dict) -> None:
    calls = [{"name": c["name"], "input": c["input"], "is_error": c["is_error"]} for c in run["tool_calls"]]
    conn.execute(
        "INSERT OR REPLACE INTO results VALUES (" + ",".join("?" * 19) + ")",
        (run_id, case["id"], case.get("category"), repeat_idx, int(grade["passed"]), grade["score"],
         int(grade["tools_ok"]), int(grade["args_ok"]), int(grade["answer_ok"]),
         json.dumps(grade["reasons"]), json.dumps(calls), run.get("final_text"),
         run.get("stop_reason"), run.get("error"), run.get("served_by"), int(run.get("fallback_used", False)),
         run.get("input_tokens"), run.get("output_tokens"), run.get("latency_s")))
    conn.commit()


def set_baseline(conn, run_id: int, name: str = "baseline") -> None:
    conn.execute("INSERT OR REPLACE INTO baselines VALUES (?,?,?)", (name, run_id, _now()))
    conn.commit()


def resolve_run(conn, ref: str | int) -> int:
    """Accepts a run id, 'latest', or a baseline name."""
    ref = str(ref)
    if ref.isdigit():
        row = conn.execute("SELECT id FROM runs WHERE id=?", (int(ref),)).fetchone()
    elif ref == "latest":
        row = conn.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
    else:
        row = conn.execute("SELECT run_id AS id FROM baselines WHERE name=?", (ref,)).fetchone()
    if row is None:
        raise LookupError(f"no run found for {ref!r}")
    return row["id"]


def get_run(conn, run_id: int) -> sqlite3.Row:
    return conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()


def list_runs(conn) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT r.*, GROUP_CONCAT(b.name) AS baselines,"
        " (SELECT AVG(passed) FROM results WHERE run_id=r.id) AS pass_rate"
        " FROM runs r LEFT JOIN baselines b ON b.run_id=r.id GROUP BY r.id ORDER BY r.id").fetchall()


def case_stats(conn, run_id: int) -> dict[str, dict]:
    """Per case: pass rate, mean score, repeats, failure reasons, tool sequences seen."""
    stats: dict[str, dict] = {}
    for row in conn.execute("SELECT * FROM results WHERE run_id=? ORDER BY case_id, repeat_idx", (run_id,)):
        s = stats.setdefault(row["case_id"], {"category": row["category"], "n": 0, "passes": 0,
                                              "score_sum": 0.0, "reasons": [], "sequences": [],
                                              "fallbacks": 0, "errors": 0})
        s["n"] += 1
        s["passes"] += row["passed"]
        s["score_sum"] += row["score"]
        s["fallbacks"] += row["fallback_used"] or 0
        s["errors"] += 1 if row["error"] else 0
        s["sequences"].append(" -> ".join(c["name"] for c in json.loads(row["tool_calls"])) or "(no tools)")
        if not row["passed"]:
            s["reasons"].extend(json.loads(row["reasons"]))
    for s in stats.values():
        s["pass_rate"] = s["passes"] / s["n"]
        s["mean_score"] = s["score_sum"] / s["n"]
    return stats
