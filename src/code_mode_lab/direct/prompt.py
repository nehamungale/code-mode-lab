"""What the model is told. Kept identical across modes except for how tools are called."""

SYSTEM = """You are running experiments in an automated formulation lab.

Goal: find the tablet formulation with the highest true % of drug dissolved at 30 minutes.
Inputs: polymer_pct (5-40), surfactant_pct (0-5), compression_kn (5-25).

You have {budget} experiments. Measurements are noisy. GP fitting, prediction and
proposals are free. When you are confident, or have no experiments left, call
report_result with the formulation you believe is truly best. That ends the run."""

TASK = "Find the best formulation. You have {budget} experiments."
