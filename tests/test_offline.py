"""Offline tests for the harness itself (no API calls): `pytest` runs these by default."""

from types import SimpleNamespace as NS

import pytest

from tripagent import report, store, tools
from tripagent.agent import TripAgent
from tripagent.grading import grade, resolve
from tripagent.runner import load_cases, run_suite

CASES = load_cases()


# --------------------------------------------------------------------------- cases file

def test_eighty_unique_cases():
    assert len(CASES) == 80
    assert len({c["id"] for c in CASES}) == 80


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_case_is_well_formed(case):
    assert case["query"].strip()
    for step in case["expected"]:
        assert step, "empty step"
        for call in step:
            assert call["tool"] in tools.TOOL_FUNCS
            for v in call.get("args", {}).values():
                for opt in v if isinstance(v, list) else [v]:
                    assert "{" not in resolve(opt)  # every template resolves
    for check in case.get("answer_contains", []):
        for opt in check if isinstance(check, list) else [check]:
            assert "{" not in resolve(opt)


# --------------------------------------------------------------------------- tools

def test_tools_are_deterministic():
    a = tools.search_flights("SFO", "Tokyo", "2027-04-10")
    b = tools.search_flights("San Francisco", "HND", "2027-04-10")
    assert a == b
    assert a["flights"] == sorted(a["flights"], key=lambda f: f["price_usd"])


def test_tool_errors_are_reported_not_raised():
    text, is_error = tools.execute_tool("get_weather", {"city": "Atlantis", "date": "2027-01-01"})
    assert is_error and "Unknown city" in text
    text, is_error = tools.execute_tool("search_hotels", {"city": "Rome", "check_in": "2027-01-05",
                                                          "check_out": "2027-01-02"})
    assert is_error
    _, is_error = tools.execute_tool("get_weather", {"city": "Rome"})
    assert is_error


# --------------------------------------------------------------------------- grading

def _run(*calls, text="ok", error=None):
    return {"tool_calls": [{"name": n, "input": a, "result": "", "is_error": False} for n, a in calls],
            "final_text": text, "stop_reason": "end_turn", "error": error}


CHAIN = next(c for c in CASES if c["id"] == "chain-01")
ARRIVAL = resolve("{cheapest_flight_arrival_date:SFO:HND:2027-04-10}")


def test_grade_pass_with_template_args_and_city_aliases():
    run = _run(("search_flights", {"origin": "SFO", "destination": "HND", "date": "2027-04-10"}),
               ("search_hotels", {"city": "tokyo", "check_in": ARRIVAL, "check_out": "2027-04-15"}))
    g = grade(CHAIN, run)
    assert g.passed and g.score == 1.0, g.reasons


def test_grade_fails_on_wrong_order():
    run = _run(("search_hotels", {"city": "Tokyo", "check_in": ARRIVAL, "check_out": "2027-04-15"}),
               ("search_flights", {"origin": "SFO", "destination": "HND", "date": "2027-04-10"}))
    g = grade(CHAIN, run)
    assert not g.passed and not g.tools_ok
    assert 0 < g.score < 1


def test_grade_fails_on_wrong_args_but_right_order():
    run = _run(("search_flights", {"origin": "SFO", "destination": "HND", "date": "2027-04-10"}),
               ("search_hotels", {"city": "Tokyo", "check_in": "2027-04-10", "check_out": "2027-04-14"}))
    g = grade(CHAIN, run)
    assert g.tools_ok and not g.args_ok and not g.passed


def test_any_order_within_a_step_and_dedupe():
    case = next(c for c in CASES if c["id"] == "multi-01")
    run = _run(("get_weather", {"city": "Paris", "date": "2027-06-15"}),
               ("get_weather", {"city": "London", "date": "2027-06-15"}),
               ("get_weather", {"city": "Paris", "date": "2027-06-15"}))  # exact repeat collapses
    assert grade(case, run).passed


def test_extra_call_fails_exact_case():
    case = next(c for c in CASES if c["id"] == "weather-02")
    run = _run(("get_weather", {"city": "Seattle", "date": "2027-03-02"}),
               ("search_hotels", {"city": "Seattle", "check_in": "2027-03-02", "check_out": "2027-03-03"}))
    assert not grade(case, run).passed


def test_no_tool_case_and_answer_checks():
    case = next(c for c in CASES if c["id"] == "notool-04")
    assert grade(case, _run(text="Japan uses the yen (JPY).")).passed
    assert not grade(case, _run(text="Dollars.")).passed
    assert not grade(case, _run(("get_weather", {"city": "Tokyo", "date": "2027-03-01"}), text="yen")).passed


def test_answer_numbers_with_thousands_separator():
    case = next(c for c in CASES if c["id"] == "flight-07")
    price = int(resolve("{cheapest_flight_price:London:Sydney:2027-11-02}"))
    run = _run(("search_flights", {"origin": "LHR", "destination": "SYD", "date": "2027-11-02"}),
               text=f"Cheapest is ${price:,}.")
    assert grade(case, run).passed


def test_run_error_fails():
    assert not grade(CASES[0], _run(error="rate_limited")).passed


# --------------------------------------------------------------------------- agent loop

class FakeClient:
    """Replays scripted responses; records the requests it got."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **params):
        self.requests.append({**params, "messages": list(params["messages"])})  # snapshot
        return self.script.pop(0)


def _resp(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks), model="claude-opus-5-5",
              usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, iterations=None))


def _tool(i, name, **inp):
    return NS(type="tool_use", id=f"t{i}", name=name, input=inp)


def test_agent_loop_records_calls_and_sends_results_back():
    client = FakeClient([
        _resp("tool_use", _tool(1, "search_flights", origin="SFO", destination="HND", date="2027-04-10")),
        _resp("tool_use", _tool(2, "search_hotels", city="Tokyo", check_in=ARRIVAL, check_out="2027-04-15"),
              _tool(3, "get_weather", city="Atlantis", date="2027-04-11")),
        _resp("end_turn", NS(type="text", text="Done.")),
    ])
    agent = TripAgent(client=client, system_prompt="sys")
    result = agent.run("plan it")
    assert [c.name for c in result.tool_calls] == ["search_flights", "search_hotels", "get_weather"]
    assert result.tool_calls[2].is_error
    assert result.final_text == "Done." and result.turns == 3 and result.error is None
    # both results of turn 2 go back in ONE user message
    last_user = client.requests[2]["messages"][-1]
    assert last_user["role"] == "user" and len(last_user["content"]) == 2
    assert client.requests[0]["fallbacks"] == "default"
    assert client.requests[0]["output_config"] == {"effort": "medium"}


def test_agent_max_turns():
    client = FakeClient([_resp("tool_use", _tool(i, "get_weather", city="Rome", date="2027-03-0" + str(i)))
                         for i in range(1, 4)])
    result = TripAgent(client=client, system_prompt="s", max_turns=3).run("x")
    assert result.error and result.error.startswith("max_turns")


# --------------------------------------------------------------------------- store, flaky, diff

class ScriptedAgent:
    """Stands in for TripAgent in run_suite: pass/fail decided by a function."""

    model, effort = "fake-model", "medium"

    def __init__(self, decide):
        self.decide, self.counts = decide, {}

    def run(self, query):
        n = self.counts[query] = self.counts.get(query, 0) + 1
        case = next(c for c in CASES if c["query"] == query)
        if self.decide(case["id"], n):
            calls = [NS(name=e["tool"], input={k: resolve(v[0] if isinstance(v, list) else v)
                                               for k, v in e.get("args", {}).items()})
                     for step in case["expected"] for e in step]
            # fill in args the case doesn't pin down
            for c in calls:
                c.input = {**{"check_out": "2099-01-01"}, **c.input} if c.name == "search_hotels" else c.input
            text = " ".join(resolve(a if isinstance(a, str) else a[0]) for a in case.get("answer_contains", []))
        else:
            calls, text = [], "nope"
        return NS(to_dict=lambda: {"tool_calls": [{"name": c.name, "input": c.input, "result": "",
                                                    "is_error": False} for c in calls],
                                   "final_text": text, "stop_reason": "end_turn", "error": None,
                                   "served_by": "fake-model", "fallback_used": False,
                                   "input_tokens": 1, "output_tokens": 1, "latency_s": 0.0})


def test_suite_flaky_thresholds_and_diff(tmp_path):
    db = tmp_path / "r.db"
    subset = [c for c in CASES if c["id"] in {"weather-01", "chain-01", "multi-01", "flight-02"}]
    quiet = lambda *_: None

    # baseline: flight-02 flaky (fails 1st of 5), multi-01 always fails (it has no tools in "fail" mode)
    base_agent = ScriptedAgent(lambda cid, n: not (cid == "flight-02" and n == 1) and cid != "multi-01")
    base = run_suite(subset, model="x", repeats=5, concurrency=1, db_path=db, agent=base_agent, log=quiet)
    with store.connect(db) as conn:
        text, thr = report.flaky_report(conn, base)
        assert thr["weather-01"]["status"] == "stable-pass" and thr["weather-01"]["threshold"] == 1.0
        assert thr["flight-02"]["status"] == "flaky" and thr["flight-02"]["threshold"] == 0.6
        assert thr["multi-01"]["status"] == "stable-fail"
        store.set_baseline(conn, base)

    # head: chain-01 breaks, multi-01 gets fixed
    head_agent = ScriptedAgent(lambda cid, n: cid != "chain-01")
    head = run_suite(subset, model="x", repeats=5, concurrency=1, db_path=db, agent=head_agent, log=quiet)
    with store.connect(db) as conn:
        text, summary = report.diff_runs(conn, store.resolve_run(conn, "baseline"), head)
    assert summary["worse"] == ["chain-01"]
    assert set(summary["better"]) == {"multi-01", "flight-02"}
    assert "WORSE" in text and "search_flights -> search_hotels  =>  (no tools)" in text
