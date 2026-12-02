"""uv run python -m code_mode_lab.direct --seed 0 --budget 20"""

import argparse
import json

from ..lab.tools import LabSession
from ..llm import DEBUG_MODEL
from ..telemetry.trajectory import Trajectory
from .loop import run

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--budget", type=int, default=20)
p.add_argument("--model", default=DEBUG_MODEL)
p.add_argument("--max-turns", type=int, default=40)
args = p.parse_args()

with Trajectory("direct", vars(args)) as traj:
    result = run(
        LabSession(args.seed, args.budget), traj, model=args.model, max_turns=args.max_turns
    )
print(json.dumps(result, indent=2))
print(f"log: {traj.path}")
