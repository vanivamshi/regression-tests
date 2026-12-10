"""promptfoo Python provider: runs the trip agent and returns its tool trace as JSON."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tripagent.agent import DEFAULT_MODEL, DEFAULT_PROMPT, TripAgent, load_prompt  # noqa: E402

_agents: dict = {}


def call_api(prompt, options, context):
    config = options.get("config", {}) or {}
    model = config.get("model", DEFAULT_MODEL)
    prompt_path = config.get("prompt", str(DEFAULT_PROMPT))
    effort = config.get("effort", "medium")
    key = (model, prompt_path, effort)
    if key not in _agents:
        _agents[key] = TripAgent(model=model, system_prompt=load_prompt(prompt_path), effort=effort)
    result = _agents[key].run(prompt).to_dict()
    out = {"output": json.dumps(result),
           "tokenUsage": {"prompt": result["input_tokens"], "completion": result["output_tokens"],
                          "total": result["input_tokens"] + result["output_tokens"]}}
    if result["error"]:
        out["error"] = result["error"]
    return out
