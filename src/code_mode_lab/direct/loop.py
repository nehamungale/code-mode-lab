"""Direct tool calling: the model calls lab tools one API turn at a time."""

from collections.abc import Callable
import json

from ..lab.tools import LabSession, ToolError
from ..llm import DEBUG_MODEL, base_request, create_message
from ..telemetry.trajectory import Trajectory
from .prompt import SYSTEM, TASK
from pydantic import ValidationError

StopReason = str  # "reported" | "no_report" | "max_turns" | "truncated" | "refusal"
#                   | "harness_error" | "api_error"


def run(
    session: LabSession,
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
    request = base_request(  # noqa: F841 (yours to use)
        model, SYSTEM.format(budget=session.budget), session.api_tools()
    )
    messages: list[dict] = [  # noqa: F841
        {"role": "user", "content": TASK.format(budget=session.budget)}
    ]

    # TODO(human): the loop. Hints, not answers:
    #  1. Append the response's `content` list to messages exactly as received. Thinking
    #     blocks must go back unchanged, so don't rebuild it from just the text.
    #  2. One response can hold several tool_use blocks. All their results go back
    #     together, in a single user message, in the same order.
    #  3. A tool is session.tools[name]: validate with tool.input_model.model_validate(
    #     input), then call tool.fn(validated). Results are dicts: json.dumps them.    

    stop_reason = None
    reasons = {"max_tokens": "truncated", "end_turn": "no_report", "refusal": "refusal"}
    for turn in range(max_turns):
        turn_count = turn + 1 
        response = call_model({**request, "messages": messages})
        messages.append({"role": "assistant", "content": response["content"]})

        
        if response["stop_reason"] != "tool_use":
            stop_reason = reasons.get(response["stop_reason"], response["stop_reason"])
            break

        results = []
        for block in response["content"]:
            if block["type"] == "tool_use":
                name = block["name"]
                tool = session.tools.get(name)
                try:
                    if tool is None:
                        raise ToolError(f"Unknown tool {name!r}. Available: {list(session.tools)}")
                    else:
                        args = tool.input_model.model_validate(block["input"])
                        output = tool.fn(args) # a dict
                        results.append({
                                        "type": "tool_result",
                                        "tool_use_id": block["id"],
                                        "content": json.dumps(output),                        
                                        "is_error": False,
                                    })
                except (ToolError, ValidationError) as e:
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": str(e),
                        "is_error": True,
                    })
                    continue
                except Exception as e:
                    stop_reason = "harness_error"
                    traj.log("error", error=str(e), kind=type(e).__name__)
                    break
                
                if name == "report_result":
                    stop_reason = "reported"
        
        if stop_reason is not None: 
            break
        messages.append({"role": "user", "content": results})
    else:
        stop_reason = "max_turns"

    outcome = {**session.outcome(), "stop_reason": stop_reason, "turns": turn_count}
    traj.log("run_end", **outcome)
    return outcome