"""The live regression suite: one test per case in cases/cases.json.

    pytest -m live                              # run once
    pytest -m live --save-baseline              # run once, save as baseline
    pytest -m live --repeats 5 --write-thresholds
    pytest -m live --prompt prompts/v2.txt --compare-to baseline
"""

import json

import pytest

from tripagent.grading import format_expected
from tripagent.runner import load_cases

CASES = load_cases()


@pytest.mark.live
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_case(case, suite):
    stats = suite["stats"].get(case["id"])
    assert stats is not None, f"{case['id']} has no results in run {suite['run_id']}"

    t = suite["thresholds"].get(case["id"])
    threshold = t["threshold"] if isinstance(t, dict) else 1.0
    rate = stats["pass_rate"]

    if threshold == 0.0 and rate == 0.0:
        pytest.xfail("known failing: 0 passes at baseline (threshold 0)")

    if rate < threshold:
        seqs = sorted(set(stats["sequences"]))
        pytest.fail(
            f"{case['id']}: {stats['passes']}/{stats['n']} passed, threshold {threshold:.2f}\n"
            f"  query:    {case['query']}\n"
            f"  expected: {format_expected(case)}\n"
            f"  got:      {json.dumps(seqs)}\n"
            + "\n".join(f"  why:      {r}" for r in sorted(set(stats["reasons"]))[:4]),
            pytrace=False,
        )
