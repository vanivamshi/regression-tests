"""promptfoo Python assertion: grades the agent's output with the same grader pytest uses."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tripagent.grading import grade  # noqa: E402
from tripagent.runner import load_cases  # noqa: E402

_CASES = {c["id"]: c for c in load_cases()}


def get_assert(output, context):
    case = _CASES[context["vars"]["case_id"]]
    run = json.loads(output) if isinstance(output, str) else output
    g = grade(case, run)
    tools = " -> ".join(c["name"] for c in run["tool_calls"]) or "(no tools)"
    return {"pass": g.passed, "score": g.score,
            "reason": "ok: " + tools if g.passed else "; ".join(g.reasons)}
