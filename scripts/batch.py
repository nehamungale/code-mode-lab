"""Run both arms over several seeds and summarise each run from its log.

    uv run python scripts/batch.py --provider ollama --seeds 0-4 --budget 8 [--model NAME]

Runs are sequential (a local model serves one request at a time) and each one is its own
process, so a crash in one run doesn't stop the batch. Writes runs/batch-<time>.json.
"""

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from code_mode_lab.telemetry.trajectory import read

ARMS = {"direct": "code_mode_lab.direct", "code": "code_mode_lab.codemode"}


def seeds(spec: str) -> list[int]:
    lo, _, hi = spec.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def summarise(path: Path) -> dict:
    events = read(path)
    end = next((e["data"] for e in events if e["type"] == "run_end"), None)
    if end is None:
        return {"log": str(path), "stop_reason": "no_run_end"}
    by_type = Counter(e["type"] for e in events)
    calls = [e["data"] for e in events if e["type"] == "tool_call"]
    execs = [e["data"] for e in events if e["type"] == "execution"]
    experiments = [
        tuple(e["data"]["input"].values())
        for e in events
        if e["type"] in ("tool_call", "sandbox_tool_call") and e["data"]["name"] == "run_experiment"
    ]
    rep, best = end.get("reported"), end.get("best_measured")
    return {
        "log": str(path),
        "stop_reason": end["stop_reason"],
        "turns": end["turns"],
        "experiments_used": end["experiments_used"],
        "reported_regret": rep and round(rep["regret"], 1),
        "best_measured_regret": best and round(best["regret"], 1),
        "input_tokens": end["input_tokens"],
        "cache_read_input_tokens": end["cache_read_input_tokens"],
        "output_tokens": end["output_tokens"],
        "malformed_calls": sum(c["name"] == "malformed_tool_call" for c in calls),
        "tool_errors": sum(e["data"]["is_error"] for e in events if e["type"] == "tool_result"),
        "executions": len(execs),
        "executions_ok": sum(x["status"] == "ok" for x in execs),
        "rejected": dict(Counter(x["rejected"] for x in execs if x.get("rejected"))),
        "sandbox_calls": by_type["sandbox_tool_call"],
        "distinct_recipes": len(set(experiments)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default="ollama")
    p.add_argument("--model", help="defaults to the provider's default model")
    p.add_argument("--seeds", default="0-4")
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--arms", default="direct,code")
    args = p.parse_args()

    rows = []
    for seed in seeds(args.seeds):
        for arm in args.arms.split(","):
            cmd = [sys.executable, "-m", ARMS[arm], "--provider", args.provider,
                   "--seed", str(seed), "--budget", str(args.budget)]  # fmt: skip
            if args.model:
                cmd += ["--model", args.model]
            started = time.monotonic()
            out = subprocess.run(cmd, capture_output=True, text=True, check=False)
            log = next((ln[5:] for ln in out.stdout.splitlines() if ln.startswith("log: ")), None)
            row = {"arm": arm, "seed": seed, "wall_s": round(time.monotonic() - started)}
            row |= summarise(Path(log)) if log else {"stop_reason": "crashed",
                                                     "stderr": out.stderr[-500:]}  # fmt: skip
            rows.append(row)
            print(json.dumps(row), flush=True)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = Path("runs") / f"batch-{stamp}.json"
    out_path.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=2))
    print(f"summary: {out_path}")


if __name__ == "__main__":
    main()
