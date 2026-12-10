# Trip-planning agent regression tests

A Claude trip-planning agent with mock flight, hotel and weather tools, plus a
regression suite that checks **which tools it calls, in what order, with what
arguments**, and what the final answer says. Every run is stored in SQLite,
so you can compare any two runs case by case.

```
tripagent/tools.py     mock tools (deterministic: same args -> same data)
tripagent/agent.py     the agent: a manual tool-use loop that records every call
tripagent/grading.py   grades one run against one case
tripagent/runner.py    runs the suite concurrently, stores results
tripagent/store.py     SQLite: runs, results, baselines
tripagent/report.py    flaky detection, thresholds, run-vs-run diff
cases/cases.json       the 80 cases
prompts/v1.txt         system prompt (v2.txt: a looser variant to diff against)
conftest.py            pytest options and the suite fixture
tests/test_regression.py   the live suite (marker: live)
tests/test_offline.py      tests of the harness itself (no API calls)
regress.py             CLI: runs, baseline, flaky, diff, show, export-promptfoo
promptfoo/             the same cases and grader as a promptfoo eval
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ant auth login        # or: export ANTHROPIC_API_KEY=...
pytest                # offline harness tests, no API calls
```

## The five steps

**1. The agent.** `TripAgent(model=..., system_prompt=..., effort=...).run(query)`
returns every tool call (name, args, result), the final text, tokens and latency.
The mock world's "today" is fixed at 2027-03-01 (a Monday), so "this Friday"
always means 2027-03-05.

**2. The cases.** `cases/cases.json` holds 80 cases in 11 categories: single tool,
flight-then-hotel (check-in = arrival date), weather-conditional, parallel,
full trip, no-tool / clarify, tool errors, relative dates, and comparisons.
`expected` is a list of *steps*: steps must happen in order, and calls inside one
step may happen in any order:

```json
"expected": [[{"tool": "search_flights", "args": {"origin": "SFO", "destination": "Tokyo", "date": "2027-04-10"}}],
             [{"tool": "search_hotels",  "args": {"city": "Tokyo", "check_in": "{cheapest_flight_arrival_date:SFO:HND:2027-04-10}"}}]]
```

`args` is a subset match (city names, aliases and IATA codes are treated as the same).
A list value means "any of these". `{...}` templates are filled in from the
mock tools, so cases stay correct if the mock data changes. Extra tool calls fail a
case unless it sets `"allow_extra": true`. Exact repeats of a call are ignored.
`answer_contains` checks the final text (case-insensitive; a nested list means any
of the options).

A run passes when the tool order, the arguments and the answer are all right.
`score` (0 to 1) gives partial credit, so diffs show when a case got closer to passing.

**3. Run the suite and save a baseline.**

```bash
pytest -m live --save-baseline
```

**4. Find flaky cases and set thresholds.**

```bash
pytest -m live --repeats 5 --write-thresholds --save-baseline
```

This runs every case 5 times (400 agent runs) and writes `thresholds.json`:

| observed     | threshold                                  | meaning                        |
|--------------|--------------------------------------------|--------------------------------|
| 5/5          | 1.0                                        | every repeat must pass         |
| 1-4 of 5     | rate minus one repeat (4/5 gives 0.6)      | flaky: one bad run is tolerated |
| 0/5          | 0.0, reported as xfail                     | known failure; doesn't block   |

`python regress.py flaky latest` lists the flaky cases and the different tool
sequences each one produced.

**5. Change the prompt or model and see what moved.**

```bash
pytest -m live --repeats 5 --prompt prompts/v2.txt --compare-to baseline
pytest -m live --repeats 5 --model claude-sonnet-5-5 --compare-to baseline --label sonnet
python regress.py diff baseline latest --fail-on-regression    # exit 1 if anything got worse
python regress.py show latest chain-03                         # every repeat of one case
```

The diff shows the overall pass rate and score, then each case that got worse
(with the tool sequence before and after and the reason it failed), each case
that got better, and the pass rate by category. Cases that were flaky at
baseline are tagged `(flaky)`. `--noise 0.2` ignores a change of one repeat in five.

## Options

`--model` `--prompt` `--effort` `--repeats` `--concurrency` (default 8) `--label`
`--save-baseline [NAME]` `--write-thresholds` `--compare-to RUN`
`--reuse-run RUN` (re-check thresholds against a stored run without calling the API)
`--no-fallbacks`. `-k chain` runs a subset. Write path options with `=`
(`--db=/other/results.db`): with a space, pytest can mistake a path outside the
project for a test path.

On models that support it, the agent turns on the API's server-side refusal
fallback (`fallbacks: "default"`). When a fallback model answers, the run is
marked (`served_by`, `fallback_used`) and counted in the summary, so a different
model's answer never shows up unnoticed. Use `--no-fallbacks` to compare models
strictly.

## Promptfoo

```bash
python regress.py export-promptfoo
cd promptfoo && npx promptfoo@latest eval --repeat 5 && npx promptfoo@latest view
```

This uses the same agent (`provider.py`) and the same grader (`assert_case.py`).

## Cost

One run of the suite is 80 agent runs of 1 to 4 API calls each; `--repeats 5`
multiplies that by five. Use `-k` to work on a subset of cases.
