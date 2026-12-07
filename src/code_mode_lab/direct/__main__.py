"""uv run python -m code_mode_lab.direct --seed 0 --budget 20 [--provider ollama]"""

import argparse
import json

from .. import llm, ollama
from ..lab.tools import LabSession
from ..retry import with_retries
from ..telemetry.trajectory import Trajectory
from .loop import run

PROVIDERS = {
    "anthropic": (llm.create_message, llm.DEBUG_MODEL),
    "ollama": (ollama.create_message, ollama.LOCAL_MODEL),
}

p = argparse.ArgumentParser()
p.add_argument("--provider", choices=PROVIDERS, default="anthropic")
p.add_argument("--model", help="defaults to the provider's debug model")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--budget", type=int, default=20)
p.add_argument("--max-turns", type=int, default=40)
args = p.parse_args()

call_model, default_model = PROVIDERS[args.provider]
args.model = args.model or default_model

with Trajectory("direct", vars(args)) as traj:

    def log_retry(attempt: int, error: Exception, wait_s: float) -> None:
        traj.log(
            "retry",
            attempt=attempt,
            kind=type(error).__name__,
            error=str(error),
            wait_s=round(wait_s, 2),
        )

    result = run(
        LabSession(args.seed, args.budget),
        traj,
        model=args.model,
        max_turns=args.max_turns,
        call_model=with_retries(call_model, on_retry=log_retry),
    )
print(json.dumps(result, indent=2))
print(f"log: {traj.path}")
