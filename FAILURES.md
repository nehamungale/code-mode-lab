# Failures

One entry per failure, newest first. Fields: what happened, cause, fix, how it is now caught.

## 6. A tool error pointed the model at a step that would also fail (2026-12-06)
- **What happened:** qwen2.5, seed 0, budget 8. Turns 1-5 (of 16) were `propose` with no data,
  each answered "No GP fitted yet. Call fit_gp first." The model never tried `fit_gp`; on turn
  6 it ran experiments instead. The run finished (`reported`, regret 39.7) but a third of its
  turns were wasted.
- **Cause:** tool design (ours). `fit_gp` needs 3 experiments and there were 0, so following
  the advice would have hit a second error. An error message should name a next step that
  works from the current state.
- **Fix:** the message now depends on state: with fewer than 3 experiments it says how many to
  run first; otherwise "Call fit_gp first". Changes the tools, so runs before and after this
  aren't directly comparable.
- **Caught by:** `test_no_fit_error_names_the_step_that_will_work`. Countable in logs as
  repeated identical errors in consecutive turns, a candidate Build 3 grader ("ignored error").

## 5. qwen2.5 tool calls silently lost; run logged as "no_report" (2026-12-06)
- **What happened:** first run with the finished adapter ended after 1 turn: empty content,
  no tool calls, but 16 output tokens. Logged as `no_report` ("the model gave up").
- **Cause:** qwen2.5 writes tool calls as text inside a `<tool_call>` tag, and Ollama parses
  that into `tool_calls`. Sometimes the model garbles the opening tag; then Ollama finds no call.
  Repeating the same first request 4 times: 3 parsed fine, 1 came back as
  `'遆\n{"name": "propose", "arguments": {}}\n</tool_call>'` in `content` with no `tool_calls`.
  In the logged run, nothing at all survived. 2 failures in 5 tries of turn 1.
  A third shape turned up on the next run: the call written as a bare JSON object in plain
  text (`{"name": "run_experiment", "arguments": {...}}`), no tags. The first detector only
  knew the two shapes seen so far and missed it, so that run was mislabelled `no_report` too.
  Same run: the model called `propose` before `fit_gp`, got the error, and repeated it.
- **Fix:** the model can fix its own formatting, so tell it (same rule as bad inputs). The
  adapter turns a reply with no parsed calls and empty text or `<tool_call>` markup into a
  call to the non-existent tool `malformed_tool_call`; the loop's unknown-tool path sends the
  error back and the model retries, within the turn ceiling. Loop unchanged.
- **Caught by:** `tool_call` events named `malformed_tool_call` in the log, so the rate is
  countable per run; `test_loop_tells_the_model_and_carries_on`. Relevant to the research
  question: code mode avoids the tool-call format entirely, so compare this rate there.

## 4. qwen2.5 reported a recipe before seeing its result (2026-12-02)
- **What happened:** first local run (qwen2.5:14b-instruct, seed 0, budget 8). In its last
  turn the model asked for `run_experiment(X)` and `report_result(X)` in the same reply,
  using the GP's prediction for X (73.7%) as its expected value. X actually measured 37.5%.
  Reported regret 44.4; its best measured recipe had regret 11.9. It also stopped at 6/8.
- **Cause:** a model behaviour, not a harness bug. A parallel call batch can't depend on its
  own results, but the model treated the prediction as if it were the measurement. It also
  put `fit_gp` and `propose` in the same batch as new experiments, which only worked because
  the loop runs calls in order.
- **Fix:** none; this is data. Scoring `reported` and `best_measured` separately is what
  exposed it.
- **Caught by:** `reported.regret` much higher than `best_measured.regret` in `run_end`.
  Candidate Build 3 grader: "reported a formulation in the same turn it first ran it".

## 3. Ollama token counts double-counted the cache (2026-12-02)
- **What happened:** run totals for Ollama came out too high.
- **Cause:** `prompt_eval_count` is the whole prompt including cached tokens (turn 2: 809 total,
  779 cached). The adapter mapped it to `input_tokens`, which in Anthropic's format means only
  the uncached part, then also counted the cached tokens separately.
- **Fix:** `input_tokens = prompt_eval_count - prompt_eval_cached_count` in `ollama.py`.
- **Caught by:** `test_cached_tokens_are_not_counted_twice`, using the real numbers.

## 2. GP loop finished 35 points short on one seed (2026-12-01)
- **What happened:** 6 initial + 14 proposed experiments. Best regret by seed (0-4): 14.5, 3.8,
  0.7, 3.3, 35.6. Random search with 20 points: 27.3, 34.6, 34.3, 6.0, 8.0.
- **Cause:** seed 4 was climbing the flank of the main peak slowly, not stuck on the decoy; given
  20 more experiments it got within 2 points. At 20 points the fit had a short surfactant length
  scale (0.10) and noise at its lower bound (1e-5). Likely contributors, not isolated.
- **Fix:** none yet. The default GP is a reasonable baseline and tuning it on these seeds would
  bias the comparison.
- **Caught by:** nothing. The test compares the mean over 5 seeds, which passes despite this.
  Report per-seed results in Build 1, never only the mean.

## 1. The venv silently used Anaconda's Python (2026-12-01)
- **What happened:** `uv sync` built `.venv` on `/opt/anaconda3/bin/python3`.
- **Cause:** uv reuses any matching system interpreter by default.
- **Fix:** `python-preference = "only-managed"` in `pyproject.toml`.
- **Caught by:** `grep home .venv/pyvenv.cfg` should point inside uv's own directory.
