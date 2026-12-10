"""Trip-planning agent: a manual tool-use loop on the Claude Messages API.

A manual loop (instead of the SDK's tool runner) so every tool call, its
arguments and its result are recorded in order: that trace is exactly what the
regression suite grades.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import anthropic

from .tools import TOOL_SCHEMAS, execute_tool

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
TODAY = "2027-03-01"  # fixed "today" so relative dates ("next Friday") are deterministic
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_PROMPT = PROMPTS_DIR / "v1.txt"

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2",
                   "claude-fable-5-1", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class ToolCall:
    name: str
    input: dict
    result: str
    is_error: bool


@dataclass
class AgentResult:
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_text: str = ""
    stop_reason: str | None = None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    served_by: str | None = None      # model that produced the last response
    fallback_used: bool = False       # a refusal fallback model answered some turn
    error: str | None = None          # API / loop error; the run counts as failed
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def load_prompt(path: str | Path = DEFAULT_PROMPT) -> str:
    return Path(path).read_text().replace("{today}", TODAY)


class TripAgent:
    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        system_prompt: str | None = None,
        effort: str | None = DEFAULT_EFFORT,
        max_turns: int = 12,
        max_tokens: int = 16000,
        fallbacks: bool | None = None,
    ):
        self.client = client or anthropic.Anthropic(max_retries=5)
        self.model = model
        self.system_prompt = system_prompt if system_prompt is not None else load_prompt()
        self.effort = effort
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        # On by default where supported. A fallback means another model answered, so it is
        # recorded on the result (and shown in reports) rather than silently mixed in.
        self.fallbacks = model in FALLBACK_MODELS if fallbacks is None else fallbacks

    def _request_params(self, messages: list) -> dict:
        params: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": self.system_prompt,
            "tools": TOOL_SCHEMAS,
            "messages": messages,
        }
        if self.effort:
            params["output_config"] = {"effort": self.effort}
        if self.fallbacks:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    def run(self, query: str) -> AgentResult:
        result = AgentResult()
        messages: list = [{"role": "user", "content": query}]
        start = time.monotonic()
        try:
            self._loop(messages, result)
        except anthropic.BadRequestError as e:
            result.error = f"bad_request: {e.message}"
        except anthropic.RateLimitError as e:
            result.error = f"rate_limited: {e.message}"
        except anthropic.APIStatusError as e:
            result.error = f"api_error_{e.status_code}: {e.message}"
        except anthropic.APIConnectionError as e:
            result.error = f"connection_error: {e}"
        result.latency_s = round(time.monotonic() - start, 2)
        return result

    def _loop(self, messages: list, result: AgentResult) -> None:
        for _ in range(self.max_turns):
            response = self.client.beta.messages.create(**self._request_params(messages))
            result.turns += 1
            usage = response.usage
            result.input_tokens += (usage.input_tokens or 0) + (getattr(usage, "cache_read_input_tokens", 0) or 0)
            result.output_tokens += usage.output_tokens or 0
            result.served_by = getattr(response, "model", None)
            if any(getattr(it, "type", None) == "fallback_message"
                   for it in (getattr(usage, "iterations", None) or [])):
                result.fallback_used = True
            result.stop_reason = response.stop_reason

            # Content goes back unchanged (thinking and fallback blocks included).
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason != "tool_use":
                # end_turn, stop_sequence, refusal, max_tokens: the run is over.
                result.final_text = "\n".join(
                    b.text for b in response.content if b.type == "text").strip()
                if response.stop_reason == "max_tokens":
                    result.error = "max_tokens: response was cut off"
                return

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                text, is_error = execute_tool(block.name, block.input)
                result.tool_calls.append(ToolCall(block.name, dict(block.input or {}), text, is_error))
                tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                     "content": text, "is_error": is_error})
            # All results for one assistant turn go back in a single user message.
            messages.append({"role": "user", "content": tool_results})

        result.error = f"max_turns: no final answer after {self.max_turns} turns"
