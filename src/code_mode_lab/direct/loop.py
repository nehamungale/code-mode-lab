"""Direct tool calling: the model calls lab tools one API turn at a time."""

import json
import time
from collections.abc import Callable

import httpx
from pydantic import ValidationError

from ..lab.tools import Session, ToolError
from ..llm import DEBUG_MODEL, APIError, base_request, create_message
from ..telemetry.pricing import cost_usd
from ..telemetry.trajectory import Trajectory
from .prompt import SYSTEM, TASK

StopReason = str  # "reported" | "no_report" | "max_turns" | "truncated" | "refusal"
#                   | "harness_error" | "api_error"


def run(
    session: Session,
    traj: Trajectory,
    *,
    model: str = DEBUG_MODEL,
    max_turns: int = 40,
    call_model: Callable[[dict], dict] = create_message,
) -> dict:
    """Drive one run to completion. Returns the run_end data, after logging it.

    Your design, as agreed:
      One turn   send the conversation, get a response, append the model's message,
                 run each tool it asked for, append the results, repeat.
      Errors     go to whoever can fix them:
                   ToolError / pydantic.ValidationError / unknown tool name
                       -> back to the model as a tool_result with is_error: true
                   any other exception from a tool -> stop, "harness_error"
                   APIError / httpx errors -> stop, "api_error" (retries come later)
      Stopping   the model ends the run by calling report_result successfully: stop
                 right there, with no extra model call. Your code owns the ceiling:
                 max_turns model calls, and the lab enforces the experiment budget.
                 Other endings:
                   stop_reason "end_turn" without a report  -> "no_report"
                   stop_reason "max_tokens"                 -> "truncated"
                   stop_reason "refusal"                    -> "refusal"
      Recording  log llm_request, llm_response (traj.llm_response does the cost),
                 tool_call, tool_result, error. Finish with ONE "run_end" event whose
                 data is session.outcome() plus:
                   stop_reason, turns (= model calls made), input_tokens,
                   output_tokens, cache_read_input_tokens, cache_creation_input_tokens,
                   cost_usd (None if any call's cost was None)

    `call_model` is the API call; tests pass a fake here.

    Response shape (a dict): {"stop_reason": ..., "content": [blocks], "usage": {...},
    "model": ...}. Block types you'll see: "text", "thinking", "tool_use"
    ({"id", "name", "input"}). A tool result block is
    {"type": "tool_result", "tool_use_id": ..., "content": str, "is_error": bool}.

    Run `uv run pytest tests/test_direct_loop.py` to check yourself against the spec.
    """
    request = base_request(model, SYSTEM.format(budget=session.budget), session.api_tools())
    messages: list[dict] = [{"role": "user", "content": TASK.format(budget=session.budget)}]

    stop_reason = None
    reasons = {"max_tokens": "truncated", "end_turn": "no_report", "refusal": "refusal"}
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    costs = []

    for turn in range(max_turns):
        turn_count = turn + 1
        traj.log("llm_request", turn=turn_count, messages=messages)
        start = time.monotonic()
        try:
            response = call_model({**request, "messages": messages})
        except (APIError, httpx.HTTPError) as e:
            stop_reason = "api_error"
            traj.log("error", error=str(e), kind=type(e).__name__)
            break
        traj.llm_response(response, latency_s=time.monotonic() - start)

        for key in totals:
            totals[key] += response["usage"].get(key) or 0
        costs.append(cost_usd(response["model"], response["usage"]))
        messages.append({"role": "assistant", "content": response["content"]})

        if response["stop_reason"] != "tool_use":
            stop_reason = reasons.get(response["stop_reason"], response["stop_reason"])
            break

        results = []
        for block in response["content"]:
            if block["type"] == "tool_use":
                name = block["name"]
                traj.log("tool_call", id=block["id"], name=name, input=block["input"])
                tool = session.tools.get(name)
                try:
                    if tool is None:
                        raise ToolError(f"Unknown tool {name!r}. Available: {list(session.tools)}")
                    else:
                        args = tool.input_model.model_validate(block["input"])
                        output = tool.fn(args)  # a dict
                        results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block["id"],
                                "content": output
                                if isinstance(output, str)
                                else json.dumps(output),
                                "is_error": False,
                            }
                        )
                except (ToolError, ValidationError) as e:
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": str(e),
                            "is_error": True,
                        }
                    )
                    continue
                except Exception as e:  # noqa: BLE001 (any other error is our bug)
                    stop_reason = "harness_error"
                    traj.log("error", error=str(e), kind=type(e).__name__)
                    break

                if name == "report_result":
                    stop_reason = "reported"
        for r in results:
            traj.log(
                "tool_result", id=r["tool_use_id"], content=r["content"], is_error=r["is_error"]
            )
        if stop_reason is not None:
            break
        messages.append({"role": "user", "content": results})
    else:
        stop_reason = "max_turns"

    total_cost = None if None in costs else sum(costs)
    outcome = {
        **session.outcome(),
        "stop_reason": stop_reason,
        "turns": turn_count,
        **totals,
        "cost_usd": total_cost,
    }
    traj.log("run_end", **outcome)
    return outcome
