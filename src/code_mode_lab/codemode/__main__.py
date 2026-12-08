"""uv run python -m code_mode_lab.codemode --seed 0 --budget 20 [--provider ollama]

The direct loop, unchanged, driving the code-mode tool set (execute + report_result).
"""

import argparse
import json
import sys

from ..direct.loop import run
from ..lab.tools import LabSession
from ..providers import PROVIDERS
from ..retry import with_retries
from ..telemetry.trajectory import Trajectory
from . import sandbox
from .session import CodeModeSession

p = argparse.ArgumentParser()
p.add_argument("--provider", choices=PROVIDERS, default="anthropic")
p.add_argument("--model", help="defaults to the provider's debug model")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--budget", type=int, default=20)
p.add_argument("--max-turns", type=int, default=40)
p.add_argument("--timeout-s", type=float, default=30.0, help="per execution")
p.add_argument("--max-calls", type=int, default=200, help="tool calls per execution")
args = p.parse_args()

if not sandbox.docker_available():
    sys.exit("Docker isn't running (start OrbStack).")
sandbox.build_image()  # quick when nothing changed: Docker reuses its cache

call_model, default_model = PROVIDERS[args.provider]
args.model = args.model or default_model

with Trajectory("code", vars(args)) as traj:

    def log_retry(attempt: int, error: Exception, wait_s: float) -> None:
        traj.log("retry", attempt=attempt, kind=type(error).__name__, error=str(error),
                 wait_s=round(wait_s, 2))  # fmt: skip

    session = CodeModeSession(
        LabSession(args.seed, args.budget),
        timeout_s=args.timeout_s,
        max_calls=args.max_calls,
        on_event=lambda type, data: traj.log(type, **data),
    )
    result = run(
        session,
        traj,
        model=args.model,
        max_turns=args.max_turns,
        call_model=with_retries(call_model, on_retry=log_retry),
    )
print(json.dumps(result, indent=2))
print(f"log: {traj.path}")
