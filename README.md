# code-mode-lab

Where does code mode actually help? One self-driving-lab agent, driven three ways:
direct tool calls, code mode, and search + execute. No agent frameworks.

## Setup

    uv sync
    uv run pytest

## Layout

    src/code_mode_lab/
      lab/oracle.py            hidden ground truth: formulation in, noisy dissolution out
      lab/surrogate.py         GP fit, prediction and expected-improvement proposals
      telemetry/trajectory.py  append-only JSONL event log, one file per run
      telemetry/pricing.py     usage block -> dollars (None when unknown)
    runs/                      trajectories (gitignored)
    FAILURES.md                what broke, why, and the fix

The oracle is a synthetic toy function, not a model of any real formulation.
