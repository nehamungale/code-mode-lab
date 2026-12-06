"""Ollama behind the same `call_model` interface as llm.create_message.

Takes an Anthropic-shaped request and returns an Anthropic-shaped response, so the loop
never knows which provider it's talking to. Checked against Ollama 0.40.5.
"""

import json
import uuid
from typing import Any

import httpx

from .llm import APIError

OLLAMA_URL = "http://localhost:11434/api/chat"
LOCAL_MODEL = "qwen2.5:14b-instruct"
# Not a real tool. Stands in for a tool call whose format broke; see to_blocks.
MALFORMED_TOOL = "malformed_tool_call"
# Ollama's default context window can be far smaller than the model's limit, and an
# over-long conversation is cut silently. Set it explicitly.
CONTEXT_TOKENS = 32_768


def create_message(request: dict, *, timeout: float = 600.0) -> dict:
    r = httpx.post(OLLAMA_URL, json=to_ollama(request), timeout=timeout)
    if r.status_code != 200:
        raise APIError(r.status_code, "ollama_error", r.text[:500], r.headers)
    return from_ollama(r.json())


# --- request: Anthropic shape -> Ollama shape ---


def to_ollama(request: dict) -> dict:
    messages = [{"role": "system", "content": request["system"]}]
    tool_names: dict[str, str] = {}  # tool_use id -> name, for the "tool" messages
    for m in request["messages"]:
        messages.extend(_message(m, tool_names))
    return {
        "model": request["model"],
        "messages": messages,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in request["tools"]
        ],
        "stream": False,
        "options": {"num_ctx": CONTEXT_TOKENS, "num_predict": request["max_tokens"]},
    }


def _message(m: dict, tool_names: dict[str, str]) -> list[dict]:
    if isinstance(m["content"], str):
        return [{"role": m["role"], "content": m["content"]}]
    blocks = m["content"]
    if m["role"] == "assistant":
        calls = [b for b in blocks if b["type"] == "tool_use"]
        tool_names.update({b["id"]: b["name"] for b in calls})
        out: dict[str, Any] = {"role": "assistant", "content": _text(blocks)}
        if calls:
            out["tool_calls"] = [
                {"id": b["id"], "function": {"name": b["name"], "arguments": b["input"]}}
                for b in calls
            ]
        return [out]
    # user turn: each tool_result becomes its own "tool" message, in order
    replies: list[dict] = []
    for b in blocks:
        if b["type"] == "tool_result":
            # Ollama has no error flag, so say it in words.
            prefix = "ERROR: " if b.get("is_error") else ""
            replies.append(
                {
                    "role": "tool",
                    "tool_call_id": b["tool_use_id"],
                    "tool_name": tool_names.get(b["tool_use_id"], ""),
                    "content": prefix + b["content"],
                }
            )
        elif b["type"] == "text":
            replies.append({"role": "user", "content": b["text"]})
    return replies


def _text(blocks: list[dict]) -> str:
    return "\n".join(b["text"] for b in blocks if b["type"] == "text")


# --- response: Ollama shape -> Anthropic shape ---


def from_ollama(body: dict) -> dict:
    content, stop_reason = to_blocks(body["message"], body.get("done_reason"))
    cached = body.get("prompt_eval_cached_count") or 0
    return {
        "id": f"ollama-{body.get('created_at', '')}",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": content,
        "stop_reason": stop_reason,
        "usage": {
            # prompt_eval_count is the WHOLE prompt, cached part included (seen on a real
            # run: 809 total, 779 cached). Anthropic's input_tokens is the uncached part.
            "input_tokens": body.get("prompt_eval_count", 0) - cached,
            "output_tokens": body.get("eval_count", 0),
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": 0,
        },
    }


def to_blocks(message: dict, done_reason: str | None) -> tuple[list[dict], str]:
    """Turn Ollama's reply message into (Anthropic content blocks, Anthropic stop_reason).

    Input, as Ollama 0.40.5 sends it:
        message = {"role": "assistant", "content": "some text or empty",
                   "tool_calls": [{"id": "call_x", "function": {"name": ..., "arguments": {...}}}]}
        ("tool_calls" may be missing; "id" may be missing on older versions)
        done_reason = "stop" | "length" | None

    Output:
        blocks: a {"type": "text", "text": ...} block first, only if there is text,
                then one {"type": "tool_use", "id", "name", "input"} block per call, in order.
        stop_reason: "tool_use" if there are any calls, "max_tokens" if cut off by length,
                otherwise "end_turn".
        A broken call (no parsed calls, but text that looks like an attempted call; see
        _looks_like_call) becomes a single call to MALFORMED_TOOL with the raw text as input.

    Run `uv run pytest tests/test_ollama.py` to check.
    """
    calls = message.get("tool_calls") or []

    blocks = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})

    for call in calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id") or f"gen_{uuid.uuid4().hex[:12]}",
                "name": call["function"]["name"],
                "input": call["function"]["arguments"],
            }
        )

    if done_reason == "length":
        return blocks, "max_tokens"
    if calls:
        return blocks, "tool_use"

    # No parsed calls, but the text looks like an attempted call: the format broke
    # (FAILURES.md #5). Report it as a call to a tool that
    # doesn't exist: the loop's unknown-tool path tells the model, and it's logged.
    content = message.get("content") or ""
    if _looks_like_call(content):
        broken = {
            "type": "tool_use",
            "id": f"gen_{uuid.uuid4().hex[:12]}",
            "name": MALFORMED_TOOL,
            "input": {"raw": content},
        }
        return [broken], "tool_use"
    return blocks, "end_turn"


def _looks_like_call(text: str) -> bool:
    """Shapes of broken calls seen from qwen2.5 (FAILURES.md #5): empty text, leftover
    <tool_call> markup, or a bare JSON object like {"name": ..., "arguments": ...}."""
    t = text.strip()
    if not t or "tool_call>" in t:
        return True
    t = t.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        obj = json.loads(t)
    except ValueError:
        return False
    return isinstance(obj, dict) and "name" in obj
