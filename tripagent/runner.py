"""Run the case suite against the agent (concurrently), grade, and store results."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import store
from .agent import DEFAULT_PROMPT, TripAgent, load_prompt
from .grading import grade

CASES_PATH = Path(__file__).resolve().parent.parent / "cases" / "cases.json"


def load_cases(path: str | Path = CASES_PATH) -> list[dict]:
    cases = json.loads(Path(path).read_text())
    ids = [c["id"] for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate case ids: {sorted(dupes)}")
    return cases


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def run_suite(
    cases: list[dict],
    *,
    model: str,
    prompt_path: str | Path = DEFAULT_PROMPT,
    effort: str | None = "medium",
    repeats: int = 1,
    concurrency: int = 8,
    label: str | None = None,
    fallbacks: bool | None = None,
    db_path: str | Path = store.DEFAULT_DB,
    agent: TripAgent | None = None,
    log=lambda msg: print(msg, file=sys.stderr, flush=True),
) -> int:
    """Runs every case `repeats` times; returns the new run id."""
    system_prompt = load_prompt(prompt_path)
    agent = agent or TripAgent(model=model, system_prompt=system_prompt, effort=effort, fallbacks=fallbacks)

    with store.connect(db_path) as conn:
        run_id = store.create_run(
            conn, label=label, model=agent.model, effort=agent.effort, prompt_path=prompt_path,
            prompt_hash=prompt_hash(system_prompt), repeats=repeats, n_cases=len(cases))
        jobs = [(c, r) for c in cases for r in range(repeats)]
        log(f"run {run_id}: {len(cases)} cases x {repeats} repeats = {len(jobs)} agent runs "
            f"on {agent.model} (effort={agent.effort}, prompt={Path(prompt_path).name})")
        lock, done, failed = threading.Lock(), 0, 0

        def work(case, r):
            result = agent.run(case["query"]).to_dict()
            return case, r, result, grade(case, result).to_dict()

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(work, c, r) for c, r in jobs]
            for fut in as_completed(futures):
                try:
                    case, r, result, g = fut.result()
                except Exception:
                    # Not an API error (those are recorded per run): e.g. no credentials. Stop now.
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                with lock:  # one sqlite connection, written from this thread only
                    store.save_result(conn, run_id, case, r, result, g)
                    done += 1
                    failed += 0 if g["passed"] else 1
                    mark = "." if g["passed"] else "F"
                    log(f"  [{done}/{len(jobs)}] {mark} {case['id']}#{r}"
                        + ("" if g["passed"] else f"  {'; '.join(g['reasons'])[:160]}"))
        log(f"run {run_id} done: {len(jobs) - failed}/{len(jobs)} runs passed")
    return run_id
