# code-mode-lab

Where does code mode actually help? One self-driving-lab agent, the same simulated lab and the
same tools, driven two ways. No agent frameworks.

- **Direct:** each tool (`propose`, `run_experiment`, `fit_gp`) is a normal tool call. One
  call per model turn, and every result goes back into the model's context.
- **Code mode:** one tool, `execute(code)`. The model writes a program that calls the tools
  as Python functions. The program runs in a Docker sandbox (no network, read-only
  filesystem, CPU/memory/process caps, a watchdog). Every call it makes goes over a bridge
  to the host, which checks it before running the real tool, and only the program's return
  value goes back to the model.

Both arms run through the same agent loop; only the way the model reaches the tools changes.
A third arm, search + execute for large APIs, is planned and not built yet.

**Visual summary:** [one-screen panel](https://nehamungale.github.io/code-mode-lab/panel/) ·
[replay of the two budget-20 runs](https://nehamungale.github.io/code-mode-lab/panel/replay.html)
(plays back the logged runs; no model runs). Both pages are built from the run logs by
`panel/build_data.py`; hover a number to see which log entry it came from.

## Findings so far

Model `qwen3-coder:30b` through Ollama (local), seed 0 where there is one run.

| | 8 experiments: direct | 8 experiments: code mode | 20 experiments: direct | 20 experiments: code mode |
|---|---|---|---|---|
| runs | 5 seeds (mean) | 5 seeds (mean) | 1 | 1 |
| model turns | 18 | 17 | 53 | 17 |
| tokens | 42k | 42k | 238k | 83k |
| lab calls per program | – | 1.0 | – | 3.2 |
| est. cost at Claude Sonnet 5.5 prices | – | – | $0.056 | $0.041 |
| wall-clock time | – | – | 10.3 min | 11.4 min |

- **Short task:** code mode collapsed into direct mode. Every program made one tool call,
  so it saved nothing ([FAILURES #11](FAILURES.md)).
- **Longer task:** the model started composing calls (3.2 per program) and used about a
  third of the turns and tokens. One run per mode, so this is a first look, not a result.
  Answer quality (regret) shows no winner at these sample sizes.
- **Tokens are not cost.** Most of direct mode's extra tokens were cache hits, the cheapest
  kind, and output tokens were about the same in both modes. Priced at
  [Claude Sonnet 5.5 list prices](https://platform.claude.com/docs/en/about-claude/pricing),
  code mode is ~26% cheaper, not 3×. This is an estimate: the runs used a local model, so
  the token counts are Ollama's, and cache writes are not counted.
- **Fewer turns did not mean faster.** Code mode took longer in wall-clock time. Its
  sandbox time was 36 s in total; the rest was the local model writing longer turns.
- **An agent's "done" is not evidence.** In an early run, code mode's program defined its own
  fake lab, optimised it and reported an answer after 0 real experiments
  ([FAILURES #9](FAILURES.md)). The host now refuses programs that redefine a lab tool.

Two numbers the harness counts itself, never taken from the model's report:

- `experiments_used`: 0 with `stop_reason: reported` means the work was faked.
- `sandbox_calls / executions`: lab calls per program; near 1.0 means code mode isn't composing.

Next: several seeds at the longer budget.

## Setup

    uv sync
    uv run pytest

The code-mode arm needs Docker (the sandbox image builds on first run). The `anthropic`
provider needs `ANTHROPIC_API_KEY`; the `ollama` provider needs Ollama running locally.

## Running

    uv run python -m code_mode_lab.direct   --provider ollama --budget 20 --max-turns 60
    uv run python -m code_mode_lab.codemode --provider ollama --budget 20
    uv run python scripts/batch.py --provider ollama --seeds 0-4 --budget 8

Each run writes one JSONL log to `runs/`; the batch script also writes a summary,
`runs/batch-<time>.json`.

## Layout

    src/code_mode_lab/
      lab/oracle.py            hidden ground truth: formulation in, noisy dissolution out
      lab/surrogate.py         GP fit, prediction and expected-improvement proposals
      lab/tools.py             the lab tools both arms use, and the experiment budget
      direct/                  the agent loop (turns, tool dispatch, stop rules) and its CLI
      codemode/                execute tool: Docker sandbox, host bridge, stubs, code checks
      llm.py                   Claude API client
      ollama.py                adapter: Anthropic-shaped request in, Anthropic-shaped reply out
      providers.py             provider name -> client and default model
      telemetry/trajectory.py  append-only JSONL event log, one file per run
      telemetry/pricing.py     usage block -> dollars (None when unknown)
    scripts/batch.py           both arms over several seeds, with a summary per run
    runs/                      trajectories (gitignored)
    FAILURES.md                what broke, why, and the fix

The oracle is a synthetic toy function, not a model of any real formulation.
