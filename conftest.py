"""pytest wiring for the live regression suite (tests marked `live`).

The suite runs every selected case up front, concurrently, in one session
fixture; each parametrized test then only checks its case's pass rate against
its threshold. Results land in SQLite, so any two runs can be diffed later.
"""

from __future__ import annotations

import pytest

from tripagent import report, store
from tripagent.agent import DEFAULT_EFFORT, DEFAULT_MODEL, DEFAULT_PROMPT
from tripagent.runner import load_cases, run_suite


def pytest_addoption(parser):
    g = parser.getgroup("trip regression")
    g.addoption("--model", default=DEFAULT_MODEL, help="model id to test")
    g.addoption("--prompt", default=str(DEFAULT_PROMPT), help="system prompt file")
    g.addoption("--effort", default=DEFAULT_EFFORT, help="low|medium|high|xhigh|max, or '' to omit")
    g.addoption("--repeats", type=int, default=1, help="runs per case (use 5 to find flaky cases)")
    g.addoption("--concurrency", type=int, default=8, help="agent runs in parallel")
    g.addoption("--label", default=None, help="free-text label stored with the run")
    g.addoption("--no-fallbacks", action="store_true", help="disable server-side refusal fallbacks")
    g.addoption("--db", default=str(store.DEFAULT_DB), help="SQLite results file")
    g.addoption("--thresholds", default=str(report.THRESHOLDS_PATH), help="per-case pass thresholds")
    g.addoption("--save-baseline", nargs="?", const="baseline", default=None, metavar="NAME",
                help="mark this run as the baseline (default name: baseline)")
    g.addoption("--write-thresholds", action="store_true",
                help="after a repeated run, write per-case thresholds from observed pass rates")
    g.addoption("--compare-to", default=None, metavar="RUN",
                help="print a diff against a baseline name, run id or 'latest'")
    g.addoption("--reuse-run", default=None, metavar="RUN",
                help="grade against a stored run instead of calling the API")


def pytest_configure(config):
    config.addinivalue_line("markers", "live: calls the Claude API (the regression suite)")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    # trylast: runs after -k / -m deselection, so only selected cases get executed.
    config._trip_selected = {
        item.callspec.params["case"]["id"] for item in items
        if item.get_closest_marker("live") and hasattr(item, "callspec") and "case" in item.callspec.params
    }


@pytest.fixture(scope="session")
def suite(request):
    cfg = request.config
    db = cfg.getoption("--db")
    selected = getattr(cfg, "_trip_selected", set())
    cases = [c for c in load_cases() if c["id"] in selected]

    if cfg.getoption("--reuse-run"):
        with store.connect(db) as conn:
            run_id = store.resolve_run(conn, cfg.getoption("--reuse-run"))
    else:
        capman = cfg.pluginmanager.getplugin("capturemanager")
        with capman.global_and_fixture_disabled():  # show live progress
            try:
                run_id = _run(cfg, cases, db)
            except TypeError as e:
                if "authentication" in str(e):
                    pytest.exit("No Claude API credentials: run `ant auth login` or set ANTHROPIC_API_KEY",
                                returncode=2)
                raise
    cfg._trip_run_id = run_id
    with store.connect(db) as conn:
        stats = store.case_stats(conn, run_id)
    return {"run_id": run_id, "stats": stats,
            "thresholds": report.load_thresholds(cfg.getoption("--thresholds"))}


def _run(cfg, cases, db) -> int:
    return run_suite(
        cases,
        model=cfg.getoption("--model"),
        prompt_path=cfg.getoption("--prompt"),
        effort=cfg.getoption("--effort") or None,
        repeats=cfg.getoption("--repeats"),
        concurrency=cfg.getoption("--concurrency"),
        label=cfg.getoption("--label"),
        fallbacks=False if cfg.getoption("--no-fallbacks") else None,
        db_path=db,
    )


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    run_id = getattr(config, "_trip_run_id", None)
    if run_id is None:
        return
    tr = terminalreporter
    with store.connect(config.getoption("--db")) as conn:
        tr.section(f"trip regression: run {run_id}")
        stats = store.case_stats(conn, run_id)
        n = sum(s["n"] for s in stats.values())
        passes = sum(s["passes"] for s in stats.values())
        fallbacks = sum(s["fallbacks"] for s in stats.values())
        tr.write_line(f"{passes}/{n} agent runs passed ({passes / max(n, 1):.1%}) across {len(stats)} cases"
                      + (f"; {fallbacks} runs answered by a fallback model" if fallbacks else ""))

        if any(s["n"] > 1 for s in stats.values()):
            text, thresholds = report.flaky_report(conn, run_id)
            tr.write_line(text)
            if config.getoption("--write-thresholds"):
                report.write_thresholds(thresholds, run_id, config.getoption("--thresholds"))
                tr.write_line(f"\nwrote thresholds -> {config.getoption('--thresholds')}")

        name = config.getoption("--save-baseline")
        if name:
            store.set_baseline(conn, run_id, name)
            tr.write_line(f"\nsaved run {run_id} as baseline '{name}'")

        compare = config.getoption("--compare-to")
        if compare:
            try:
                base_id = store.resolve_run(conn, compare)
            except LookupError as e:
                tr.write_line(f"\ncannot compare: {e}")
                return
            flaky = {k for k, v in report.load_thresholds(config.getoption("--thresholds")).items()
                     if isinstance(v, dict) and v.get("status") == "flaky"}
            text, _ = report.diff_runs(conn, base_id, run_id, flaky_ids=flaky)
            tr.section(f"diff vs {compare} (run {base_id})")
            tr.write_line(text)
