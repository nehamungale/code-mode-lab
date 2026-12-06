from code_mode_lab.lab.tools import LabSession
from code_mode_lab.llm import base_request
from code_mode_lab.ollama import from_ollama, to_blocks, to_ollama

CALL = {"function": {"name": "run_experiment", "arguments": {"polymer_pct": 10}}}


# --- your function: to_blocks ---


def test_text_and_calls_keep_ids_and_order():
    msg = {
        "content": "Trying two.",
        "tool_calls": [{"id": "a", **CALL}, {"id": "b", **CALL}],
    }
    blocks, stop = to_blocks(msg, "stop")
    assert stop == "tool_use"
    assert blocks[0] == {"type": "text", "text": "Trying two."}
    assert [(b["type"], b["id"]) for b in blocks[1:]] == [("tool_use", "a"), ("tool_use", "b")]
    assert blocks[1]["name"] == "run_experiment"
    assert blocks[1]["input"] == {"polymer_pct": 10}


def test_missing_ids_are_generated_and_unique():
    blocks, _ = to_blocks({"content": "", "tool_calls": [CALL, CALL]}, "stop")
    ids = [b["id"] for b in blocks]
    assert all(isinstance(i, str) and i for i in ids)
    assert len(set(ids)) == 2


def test_no_empty_text_block():
    blocks, _ = to_blocks({"content": "", "tool_calls": [{"id": "a", **CALL}]}, "stop")
    assert [b["type"] for b in blocks] == ["tool_use"]


def test_plain_reply_ends_turn():
    blocks, stop = to_blocks({"content": "Done."}, "stop")
    assert stop == "end_turn" and blocks == [{"type": "text", "text": "Done."}]


def test_cut_off_reply_is_max_tokens():
    _, stop = to_blocks({"content": "Let me thin"}, "length")
    assert stop == "max_tokens"


# --- the parts already written ---


def test_request_translation_round_trip():
    session = LabSession(seed=0, budget=5)
    request = base_request("qwen2.5:14b-instruct", "SYS", session.api_tools())
    request["messages"] = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "t1", "name": "run_experiment", "input": {"x": 1}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "bad", "is_error": True},
            ],
        },
    ]
    body = to_ollama(request)
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assistant, tool = body["messages"][2], body["messages"][3]
    assert assistant["content"] == "ok"
    assert assistant["tool_calls"][0]["function"]["arguments"] == {"x": 1}
    assert tool["tool_name"] == "run_experiment" and tool["content"] == "ERROR: bad"
    assert {t["function"]["name"] for t in body["tools"]} == set(session.tools)
    assert body["options"]["num_ctx"] >= 16_000


def test_usage_maps_and_unknown_model_cost_is_none():
    from code_mode_lab.telemetry.pricing import cost_usd

    body = {
        "model": "qwen2.5:14b-instruct",
        "message": {"role": "assistant", "content": "hi"},
        "done_reason": "stop",
        "prompt_eval_count": 185,
        "eval_count": 173,
    }
    resp = from_ollama(body)
    assert resp["usage"]["input_tokens"] == 185 and resp["usage"]["output_tokens"] == 173
    assert cost_usd(resp["model"], resp["usage"]) is None


def test_cached_tokens_are_not_counted_twice():
    """Real numbers from turn 2 of a qwen2.5 run: 809 prompt tokens, 779 from cache."""
    from code_mode_lab.telemetry.pricing import prompt_tokens

    body = {
        "model": "qwen2.5:14b-instruct",
        "message": {"role": "assistant", "content": "hi"},
        "done_reason": "stop",
        "prompt_eval_count": 809,
        "prompt_eval_cached_count": 779,
        "eval_count": 155,
    }
    usage = from_ollama(body)["usage"]
    assert usage["input_tokens"] == 30 and usage["cache_read_input_tokens"] == 779
    assert prompt_tokens(usage) == 809


# --- broken tool calls (FAILURES.md #5) ---

GARBLED = '遆\n{"name": "propose", "arguments": {}}\n</tool_call>'  # seen on a real run


def test_garbled_and_empty_replies_become_malformed_calls():
    from code_mode_lab.ollama import MALFORMED_TOOL

    for content in (GARBLED, "", "   "):
        blocks, stop = to_blocks({"content": content}, "stop")
        assert stop == "tool_use"
        assert [b["name"] for b in blocks] == [MALFORMED_TOOL]
        assert blocks[0]["input"] == {"raw": content}


def test_cut_off_empty_reply_is_still_max_tokens():
    _, stop = to_blocks({"content": ""}, "length")
    assert stop == "max_tokens"


def test_loop_tells_the_model_and_carries_on(tmp_path):
    """Your loop, unchanged: broken call -> error back to the model -> it recovers."""
    import json

    from code_mode_lab.direct.loop import run
    from code_mode_lab.telemetry.trajectory import Trajectory, read

    def ollama_reply(message):
        return from_ollama(
            {
                "model": "qwen2.5:14b-instruct",
                "message": message,
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 5,
            }
        )

    report = {
        "polymer_pct": 20,
        "surfactant_pct": 2,
        "compression_kn": 12,
        "expected_dissolution_pct": 50,
    }
    replies = [
        ollama_reply({"content": GARBLED}),
        ollama_reply(
            {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "report_result", "arguments": report}}
                ],
            }
        ),
    ]
    sent = []

    def fake(request):
        sent.append(json.loads(json.dumps(request)))
        return replies.pop(0)

    with Trajectory("direct", {}, tmp_path) as traj:
        result = run(LabSession(seed=0, budget=5), traj, call_model=fake)

    assert result["stop_reason"] == "reported" and result["turns"] == 2
    error = sent[1]["messages"][-1]["content"][0]
    assert error["is_error"] is True and "malformed_tool_call" in error["content"]
    calls = [e["data"]["name"] for e in read(traj.path) if e["type"] == "tool_call"]
    assert calls == ["malformed_tool_call", "report_result"]


def test_bare_json_call_is_malformed_but_prose_is_not():
    from code_mode_lab.ollama import MALFORMED_TOOL

    bare = '{\n  "name": "run_experiment",\n  "arguments": {\n    "polymer_pct": 22.5\n  }\n}'
    fenced = "```json\n" + bare + "\n```"
    for content in (bare, fenced):
        blocks, stop = to_blocks({"content": content}, "stop")
        assert stop == "tool_use" and blocks[0]["name"] == MALFORMED_TOOL
    for prose in ("Done. Best is 20% polymer.", '{"best": 81.2}', "[1, 2]"):
        assert to_blocks({"content": prose}, "stop")[1] == "end_turn"
