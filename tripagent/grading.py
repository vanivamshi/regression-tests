"""Grade one agent run against one test case.

A case's ``expected`` is a list of *steps*; each step is a list of expected
calls. Steps must happen in order; calls inside one step may happen in any
order (e.g. weather + hotels fetched in parallel). Each expected call is
``{"tool": name, "args": {subset of args}}``.

Arg values and answer strings may hold templates such as
``{cheapest_flight_price:SFO:HND:2027-04-10}``; they are resolved by running
the deterministic mock tools, so cases stay correct if the mock data changes.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from . import tools

CITY_KEYS = {"city", "origin", "destination"}
_TEMPLATE = re.compile(r"\{(\w+):([^{}]+)\}")


# --------------------------------------------------------------------------- templates

def _resolve_one(kind: str, args: list[str]) -> str:
    if kind == "cheapest_flight_price":
        return str(tools.search_flights(*args)["flights"][0]["price_usd"])
    if kind == "cheapest_flight_arrival_date":
        return tools.search_flights(*args)["flights"][0]["arrival"][:10]
    if kind == "cheapest_flight_id":
        return tools.search_flights(*args)["flights"][0]["flight_id"]
    if kind == "cheapest_hotel":
        return tools.search_hotels(*args)["hotels"][0]["name"]
    if kind == "cheapest_hotel_total":
        return str(tools.search_hotels(*args)["hotels"][0]["total_usd"])
    if kind == "min_flight_price":  # origin:destination:date1|date2|...
        o, d, dates = args
        return str(min(tools.search_flights(o, d, x)["flights"][0]["price_usd"]
                       for x in dates.split("|")))
    if kind == "min_hotel":  # check_in:check_out:city1|city2|...
        cin, cout, cities = args
        best = min((tools.search_hotels(c, cin, cout)["hotels"][0] for c in cities.split("|")),
                   key=lambda h: h["nightly_usd"])
        return best["name"]
    if kind == "weather":
        return tools.get_weather(*args)["condition"]
    if kind == "high_c":
        return str(tools.get_weather(*args)["high_c"])
    raise ValueError(f"unknown template {kind}")


def resolve(value):
    """Expand templates; ISO dates in templates contain ':'-free parts so split is safe."""
    if not isinstance(value, str):
        return value
    return _TEMPLATE.sub(lambda m: _resolve_one(m.group(1), m.group(2).split(":")), value)


# --------------------------------------------------------------------------- matching

def _norm(key: str, value) -> str:
    if key in CITY_KEYS:
        try:
            return tools.canonical_city(str(value))
        except tools.ToolError:
            pass
    return str(value).strip().lower()


def _args_match(expected: dict, actual: dict) -> bool:
    for key, want in expected.items():
        if key not in actual:
            return False
        options = want if isinstance(want, list) else [want]  # a list means "any of"
        if all(_norm(key, resolve(w)) != _norm(key, actual[key]) for w in options):
            return False
    return True


def _call_key(call: dict) -> tuple:
    return call["name"], tuple(sorted((k, _norm(k, v)) for k, v in call["input"].items()))


def _dedupe(calls: list[dict]) -> list[dict]:
    """Collapse exact repeats of a call (same tool, same normalized args)."""
    seen, out = set(), []
    for c in calls:
        k = _call_key(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def _match_steps(steps: list[list[dict]], actual: list[dict], use_args: bool,
                 allow_extra: bool) -> bool:
    def ok(exp, act):
        return exp["tool"] == act["name"] and (not use_args or _args_match(exp.get("args", {}), act["input"]))

    if not allow_extra:
        # Actual calls must split exactly into the steps, in order.
        if sum(len(s) for s in steps) != len(actual):
            return False
        pos = 0
        for step in steps:
            chunk = list(actual[pos:pos + len(step)])
            pos += len(step)
            for exp in step:
                hit = next((a for a in chunk if ok(exp, a)), None)
                if hit is None:
                    return False
                chunk.remove(hit)
        return True

    # Extra calls allowed: each step must be found after the previous one finished.
    cursor = 0
    for step in steps:
        used, last = set(), cursor - 1
        for exp in step:
            idx = next((i for i in range(cursor, len(actual))
                        if i not in used and ok(exp, actual[i])), None)
            if idx is None:
                return False
            used.add(idx)
            last = max(last, idx)
        cursor = last + 1
    return True


def _lcs(a: list[str], b: list[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


def _answer_ok(text: str, checks: list) -> tuple[bool, list[str]]:
    flat = re.sub(r"(?<=\d),(?=\d{3})", "", text).lower()  # "1,204" -> "1204"
    missing = []
    for check in checks:
        options = check if isinstance(check, list) else [check]
        if not any(resolve(o).lower() in flat for o in options):
            missing.append(" | ".join(resolve(o) for o in options))
    return not missing, missing


# --------------------------------------------------------------------------- grade

@dataclass
class Grade:
    passed: bool
    score: float               # 0..1, partial credit; useful for diffs
    tools_ok: bool             # right tools in the right order (names only)
    args_ok: bool              # ... and with the right arguments
    answer_ok: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def expected_names(case: dict) -> list[str]:
    return [c["tool"] for step in case.get("expected", []) for c in step]


def format_expected(case: dict) -> str:
    parts = []
    for step in case.get("expected", []):
        names = [c["tool"] for c in step]
        parts.append(names[0] if len(names) == 1 else "{" + " , ".join(names) + "}")
    return " -> ".join(parts) or "(no tools)"


def grade(case: dict, run: dict) -> Grade:
    """``run`` is AgentResult.to_dict()."""
    if run.get("error"):
        return Grade(False, 0.0, False, False, False, [f"run error: {run['error']}"])

    steps = case.get("expected", [])
    allow_extra = case.get("allow_extra", False)
    actual = _dedupe([{"name": c["name"], "input": c["input"]} for c in run["tool_calls"]])
    reasons = []

    tools_ok = _match_steps(steps, actual, use_args=False, allow_extra=allow_extra)
    args_ok = tools_ok and _match_steps(steps, actual, use_args=True, allow_extra=allow_extra)
    got = " -> ".join(c["name"] for c in actual) or "(no tools)"
    if not tools_ok:
        reasons.append(f"tool order: expected {format_expected(case)}, got {got}")
    elif not args_ok:
        reasons.append("tool args: " + "; ".join(
            f"{c['name']}({json.dumps(c['input'], sort_keys=True)})" for c in actual))

    answer_ok, missing = _answer_ok(run.get("final_text") or "", case.get("answer_contains", []))
    if missing:
        reasons.append(f"answer missing: {missing}")
    if run.get("stop_reason") == "refusal":
        answer_ok = False
        reasons.append("model refused")

    exp_names, act_names = expected_names(case), [c["name"] for c in actual]
    denom = max(len(exp_names), len(act_names))
    seq_sim = 1.0 if denom == 0 else _lcs(exp_names, act_names) / denom
    score = round((seq_sim + (1.0 if args_ok else 0.0) + (1.0 if answer_ok else 0.0)) / 3, 4)
    passed = tools_ok and args_ok and answer_ok
    return Grade(passed, 1.0 if passed else score, tools_ok, args_ok, answer_ok, reasons)
