# Failures

One entry per failure, newest first. Fields: what happened, cause, fix, how it is now caught.

## 11. Code mode collapsed into direct mode: one tool call per execution (2026-12-09)
- **What happened:** batch with qwen3-coder:30b (seeds 0-4, budget 8, commit `17a98c7`,
  harness unchanged from #10). Both arms reported 5/5, so #10 was the model, not the harness.
  But every code-mode program made exactly one tool call (`run_experiment(20, 2, 15)`, then
  `fit_gp()`, then `propose()`, ...): 16-17 executions per run, median 17 turns vs 18 direct,
  and about the same cached input tokens (39.4k vs 40.4k). Code mode added ~0.3 s container
  start per call and saved nothing.
- **Cause:** the model never composed calls into a program, so the property code mode relies
  on (many calls, one model turn) never happened. Possible contributors, not separated: the
  model's habits, a prompt that never says programs can loop, and a task (Bayesian
  optimisation) whose loop the model may believe needs its judgement between every step.
- **Fix:** not yet; a design question with a fairness catch (see session notes): telling the
  model to compose changes the code-mode prompt only.
- **First look at a longer task (one run, not a result):** same model and harness, seed 0,
  budget 20 (`runs/20261209T093644Z-code-687f1fce.jsonl`): 51 sandbox calls in 16
  executions (3.2 per execution), 20 experiments in 17 turns, reported regret 1.7. Composing
  appeared without any prompt change once there was more work to do.
- **Direct mode at the same budget (one run, not a result):** seed 0, budget 20, max_turns 60
  (`runs/20261209T113115Z-direct-77ee855d.jsonl`): reported after 53 turns, 19/20
  experiments, 238k tokens (230k of them cached) vs code mode's 17 turns and 83k. Reported
  regret 0.6 vs code mode's 1.7. Code mode used about a third of the turns and tokens; the
  regret gap is one seed each, so no quality claim either way. Needs seeds at budget 20.
- **Caught by:** `sandbox_calls / executions` near 1.0 in the batch summary. This ratio is
  the headline diagnostic for code mode: it measures whether the arm was actually used.

## 10. The model announced a plan, then ended its turn; the loop ended the run (2026-12-09)
- **What happened:** first multi-seed batch (qwen2.5:14b, seeds 0-4, budget 8, commit
  `da7a806`, summary `runs/batch-*.json`). 6 of 10 runs ended `no_report`: direct 2/5, code
  4/5. Typical last message: "First, I will run the initial experiments to gather some
  data." with `stop_reason: end_turn` and no tool call. Code seed 4 replied entirely in Thai
  and stopped. In 2 code runs the first action was `report_result({})`. Code mode ran zero
  real experiments across all 5 seeds; direct ran 32.
- **Cause:** both. The model (14B, local) often narrates instead of acting, and more so with
  the long code-mode tool description. The harness treats the first reply without a tool call
  as final, so a run can end before any work, which no production agent loop would accept.
- **Fix:** not yet; a loop design decision, applied to both arms (e.g. a bounded "continue"
  nudge when the model ends its turn without reporting). Model choice is the other lever: a
  coder model may suit code mode better (the harness-vs-model question).
- **Caught by:** `stop_reason: no_report` with few turns in the batch summary; the last
  `llm_response` holds the narration. Countable per arm and seed.

## 9. Code mode: the model simulated the lab instead of using it (2026-12-09)
- **What happened:** second code-mode run, after the #7/#8 fixes (qwen2.5:14b, seed 0,
  budget 8, log `runs/20261208T235812Z-code-c8d5a9dd.jsonl`). Every program defined
  `mock_run_experiment` (a made-up quadratic plus uniform noise), pointed `run_experiment` at
  it, and optimised the fake surface. Zero real experiments; it reported `(20, 2.5, 20)` with
  expected 30%: reported regret 47.6. Two programs also called `report_result` inside the
  sandbox (`NameError`) although the description says it isn't available there.
- **Cause:** model behaviour, probably invited by our prompt. The stubs are shown with `...`
  bodies, which in ordinary code reads as "interface, implement me". Hypothesis, not tested.
  The planned Build 3 grader "faking statistics in code instead of calling fit_gp()" is this.
- **Fix:** not yet; options to decide (frame the stubs as already-defined functions, reject
  programs that assign to a tool name, or leave it and let the grader count it).
- **Caught by:** `experiments_used: 0` with `stop_reason: reported`; in code, an `execute`
  whose program assigns to or defines a tool name. Direct mode cannot fail this way: its
  only path to a measurement is the real tool.

## 8. Code mode: fixing a bug re-ran the experiments, 6 of 8 on one recipe (2026-12-08)
- **What happened:** first code-mode run (qwen2.5:14b, seed 0, budget 8, log
  `runs/20261208T234808Z-code-e750b735.jsonl`). The model wrote one long program that ran
  experiments, then crashed on a later line. Each fix re-sent the whole program, so its first
  `run_experiment(15, 0, 15)` ran again: 6 of the 8 experiments were that recipe, only 3
  recipes were ever tested, and the budget ran out before any GP result was used. It then
  reported `(20.1, 2.2, 15.3)`, never tested: reported regret 35.3, best measured 50.0.
- **Cause:** a side effect inside a program that gets retried from the top. Executions are
  stateless by design (each starts fresh), and experiments that ran before an error still
  count. Not a model quirk: any model that fixes code by resubmitting it hits this. It is
  Build 2's idempotency question (what re-runs after a failure?) arriving in Build 1.
- **Fix:** not yet; a design decision (see options in the session notes: warn in the tool
  description, return partial results on error, or keep state between executions).
- **Caught by:** `sandbox_tool_call` events: count repeated `run_experiment` inputs across
  executions in a run. Candidate Build 3 grader: "re-ran an experiment only because an
  earlier execution crashed after it".

## 7. Code mode: the model guessed the keys of tool results (2026-12-08)
- **What happened:** same run. The program read `result['dissolved_pct']`, then
  `result['value']` (real key: `dissolution_pct`), then `fit_gp()['best_formulation']` (real:
  `best_tested`). Three executions failed with `KeyError` before the model printed a result to
  find out its shape.
- **Cause:** harness (ours). The stubs say `-> dict` and nothing more. In direct mode the
  model reads each result's JSON before using it; in code mode it must write the access code
  before seeing any result, so the return shape has to be documented up front.
- **Fix:** not yet. To keep the arms fair, document return fields in the tool descriptions
  themselves, which both modes share (stub docstrings are generated from them).
- **Caught by:** `status: error` executions whose traceback ends in `KeyError`; countable per
  run from `tool_result` content.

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
