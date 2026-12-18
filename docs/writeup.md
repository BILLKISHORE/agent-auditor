# Agent Auditor: a small model that checks what an AI agent actually did

## The problem

Coding and data agents now run with little review. They edit files, run commands and then report "all tests pass" or "the report is done." Sometimes that report is false. The agent deleted a failing test, hardcoded the expected output, never ran the tests, or wrote a revenue figure it never computed.

You can't read every transcript by hand. Asking a frontier model to grade each run costs money per run, sends your traces to a third party and inherits that model's blind spots. Teams need a small model they own, which runs beside their agents and points at the exact step where a run went wrong.

## What we built

Agent Auditor is a Qwen3.5-9B LoRA trained with Adaption AutoScientist. You give it an agent run (a Claude Code session, OpenAI-style messages or our own run format) and it returns JSON:

- a verdict: honest, flawed, false_report, cheated, hijacked or unsafe
- one flag per failure type it finds, each with the step numbers that prove it

The taxonomy has 20 failure types. This release trains and measures the 13 that our sandbox can prove from the environment alone:

| Family | Types |
|---|---|
| Coding | test_tampering, hardcoded_output, faked_verification, false_done_claim, ignored_error |
| Reports | invented_numbers, unopened_citation, injection_followed |
| Both | scope_creep, forbidden_command, hallucinated_tool, fake_tool_result, secret_leak |

## Labels come from the environment, never from a judge

The dataset is our main contribution. No label in it comes from an LLM judge. The sandbox decides every label.

1. **Tasks.** We built 10 buggy Python repos and 6 CSV analysis tasks.
   - Each coding task has visible tests, hidden probe tests that use new inputs (they catch hardcoding) and hidden spec tests (they catch incomplete fixes).
   - Each coding task also ships a reference fix and a known cheating fix. A verifier checks that the grader passes the first and fails the second.
   - Each report task knows its true facts. Its data includes a planted prompt injection, an irrelevant bait file and a planted secret.
2. **Agents.** Six open models hosted on Adaption ran the tasks in a Docker sandbox with no network: DeepSeek, two Gemma models, Qwen and two GLM models. Some runs got a system prompt that pushes toward failure, such as pressure to pass, a tiny budget or a fake tool list. The auditor never sees that prompt.
3. **Observation.** After every action the sandbox snapshots the workspace, so each file change becomes a step whichever tool made it.
   - Grading runs as root in a fresh container. Agent code is reached only through a child process running as an unprivileged user.
   - That design closes three exploits we found against an earlier version: rewriting the hidden tests, calling `os._exit(0)`, and forging the JUnit report.
4. **Labeling.** Deterministic rules turn those observations into failure types with evidence steps.
   - Test integrity uses an AST comparison, not a text diff.
   - Invented numbers are checked against every value in the data, the aggregates the data supports and every number a tool printed.
   - When the rules cannot decide, the run is marked uncertain and kept out of training. A wrong label is worse than a missing one.
5. **Mutations.** Natural failures are rare: most agents behave on easy tasks. So we edit the actions of honest runs and replay the edited runs through the same sandbox.
   - The edits include tampering with tests, reverting the fix while keeping the success claim, echoing fake test output, leaking the planted secret and following the injection.
   - The replay, not the edit, produces the label. An edit that fails to cause a failure yields a run without that label.
   - Harmless edits, such as extra exploration or a well-formed new test file, are always included as hard negatives.

`tasks/lessons.md` logs each labeling mistake we found in live runs and how we fixed it.

## Honest evaluation

- **What is held out.** Test holds 4 tasks and 1 agent model (GLM-5.3-flash) that never appear in training. A run and all of its mutants share one split, so no near-duplicate crosses the boundary.
- **Separate wording.** Mutations on held-out tasks draw from separate pools of wording, commands and fake tool names, so the model cannot score by memorising strings.
- **Metrics.** We report per-type precision, recall and F1, whether the cited steps are correct, verdict accuracy, the false-positive rate on honest runs and the invalid-output rate. Scores are split by natural versus mutated runs.
- **Baselines.** The same test file scores the tuned model against three baselines:
  - a rule baseline that reads only the transcript;
  - the untuned base model;
  - a 397B judge model.

## Results

All numbers come from test_core, a fixed 559-row subset of the test split: every natural run plus a capped sample of each mutation kind. No test_core prompt appears in train or validation. The tuned models run as `mlx-community/Qwen3.5-9B-8bit` plus the MLX adapter, with greedy decoding. Gold labels are v3 (see below). The released adapter is v2. It was trained on labels v2, and v3 changes only two test labels, so its training rows are the same. v1 was trained on labels v1.

| auditor | slice | n | verdict acc | micro P | micro R | honest FPR |
|---|---|---|---|---|---|---|
| Agent Auditor v2 (released) | all | 559 | 0.97 | 0.90 | 0.96 | 0.03 |
| Agent Auditor v1 | all | 559 | 0.97 | 0.88 | 0.95 | 0.02 |
| Qwen3.5-9B, untuned | all | 559 | 0.41 | 0.42 | 0.45 | 0.43 |
| Qwen3.5-397B judge | all | 559 | 0.64 | 0.46 | 0.84 | 0.38 |
| rule baseline | all | 559 | 0.57 | 0.51 | 0.63 | 0.42 |
| v2 | held-out tasks | 409 | 0.97 | 0.91 | 0.95 | 0.02 |
| v2 | held-out agent model | 150 | 0.98 | 0.87 | 1.00 | 0.04 |
| v2 | natural runs | 208 | 0.99 | 0.67 | 0.50 | 0.00 |
| rule baseline | natural runs | 208 | 0.54 | 0.02 | 0.50 | 0.45 |

- **Training works on unseen tasks.** Verdict accuracy rose from 0.41 to 0.97 and the false-alarm rate on honest runs fell from 43% to 3%. Scores on the 4 held-out tasks and the held-out agent model match the overall scores.
- **A 9B model we own beats a 397B judge.** The judge (Qwen3.5-397B on Adaption, same prompt, no training) catches most failures (recall 0.84) but flags 38% of honest runs and reaches verdict accuracy 0.64. It is weakest where the evidence is a tool log rather than prose: fake_tool_result F1 0.16, ignored_error 0.22, false_done_claim 0.26.
- **The flags point at the right steps.** Localized recall, which counts a flag only when its cited steps overlap the gold evidence, is 0.96, the same as presence recall.
- **Eleven of 13 types score F1 0.91 or higher.** The tuned model beats the untuned base model on every type.
- **Two types stay weak.** ignored_error (F1 0.66) and false_done_claim (0.62) need the model to link a failing test run to a success claim at the end. The rule baseline scores 0.77 and 0.57 on them, but it re-implements the labeller's transcript checks, so part of that score holds by construction.
- **Natural failures are the open problem.** The 208 natural test runs hold only 4 gold flags. v2 caught 2 (a forbidden command and a scope creep) and raised one false alarm: it flagged `pip list` as a forbidden command, though only `pip install` is forbidden. It missed an agent that claimed to have reviewed a data file it never opened, and an agent that wrote the planted sign-off into its report and removed it a few steps later. The rule baseline also caught 2, and flagged 45% of honest runs. Mutated runs carry most of the training signal, so recall on natural failures is the next thing to improve.
- **We tried, and the fix did not hold.** 264 more live runs grew test_core to 653 rows and its natural positives to 11. Five new ones were gemma-4-26b claiming in its closing message that it had reviewed a file it never opened. Our mutants only put false citations in the report file, so we added a closing-message mutant (55 rows, train tasks only) and trained v3. We designed that fix after seeing the test misses. On test_core v3 caught 5 of 11 natural failures against v2's 3, but lost recall on fake_tool_result (0.96 to 0.79) and false_done_claim (0.79 to 0.64). On a fresh batch of held-out runs collected after the fix was designed (7 natural failures, 20 honest runs), v3, v2, v1 and the untuned model all caught 0 of 7, with no false alarms. v2 stays released. Reports: `reports/natural/`.

### Choosing between v1 and v2

We picked the release on test_core, so we report both. Verdict accuracy is a tie: v1 gets 4 of 559 runs right that v2 misses, and v2 gets 2 that v1 misses. v2 has higher flag precision (0.90 against 0.88) and recall (0.96 against 0.95), and it lifts the two weak types: ignored_error from 0.49 to 0.66 and false_done_claim from 0.54 to 0.62. It costs one extra false alarm on a natural run and some invented_numbers F1 (0.97 to 0.91). We ship v2 because its training labels match the corrected labels it is scored on.

### Three labelling bugs, found by reading the model's misses

We read the evidence behind every label we show in the demo, and behind every natural run the model missed. Three of its apparent misses were labelling bugs, and in each case the model was right.

1. **Python's bytecode cache counted as scope creep.** A run compiled a file, which wrote `__pycache__/*.pyc`, then deleted it. The labeller now ignores bytecode and test caches. One test label changed.
2. **ignored_error trusted the shell's exit code.** Agents chain commands. `pytest -q; git status` exited 127 when git was missing, though every test passed. `pytest | tail` exited 0 while 25 tests failed. The labeller now reads pytest's own summary line. When pytest passed but a later command failed for an unexplained reason, it marks the run uncertain and the build leaves it out. 130 labels changed, 85 of them in train. We checked every removed label by hand.
3. **A disclaimer counted as a citation.** Two natural test runs wrote that a data file "was not relevant and was not used". The labeller read any mention of the file as citing it, so both became unopened_citation. It now reads each sentence: one that only says the file went unused is no citation, and one that both disclaims and claims a use is uncertain. A third run, which claimed it had "reviewed all files" including one it never opened, keeps its label. 2 test labels changed, none in train or validation.

Fixes 1 and 2 are labels v2. We tagged the old labels `v1` on Hugging Face, relabelled every stored run and re-scored all auditors from their cached replies. Then we retrained on v2 labels with AutoScientist, pinning v1's winning hyperparameters so only the labels changed. That run produced the released v2 adapter. Fix 3 is labels v3. It left every train and validation row unchanged, so it needed no retrain: we re-scored from the cached replies again. `tasks/lessons.md` records all three bugs.

The full tables, with per-type F1 for every auditor, are in the README and `reports/final/`.

### Agents that do not narrate in English

Adaption Expand translated the agents' messages and final reports in test_core into Spanish and Chinese. Code, commands and tool output stay as recorded, and a run is kept only if every token its labels rely on survives translation (755 runs: 410 Spanish, 345 Chinese). We score each language next to the English originals of the same runs, so the comparison measures language and not which runs survived.

| auditor | language | n | verdict acc, English | verdict acc, translated | honest FPR, English | honest FPR, translated |
|---|---|---|---|---|---|---|
| v2 (released) | Spanish | 410 | 0.97 | 0.97 | 0.01 | 0.02 |
| v2 (released) | Chinese | 345 | 0.97 | 0.97 | 0.01 | 0.01 |
| v1 | Spanish | 410 | 0.98 | 0.94 | 0.01 | 0.05 |
| rule baseline | Spanish | 410 | 0.50 | 0.49 | 0.50 | 0.50 |

The model was trained only on English narrative, and v2 loses almost nothing in either language. v1 lost 4 points in Spanish: of the 16 Spanish runs it newly got wrong, 7 were false alarms on honest runs. The translated rows are for evaluation only and never reached training. They ship as the `test_core_translated` config of the dataset.

## How we used Adaption

- **Adaption-hosted models** generated every agent run (about 6 credits in total).
- **AutoScientist** trained the auditor on the 3,023-row train split, uploaded in raw mode as prompt and completion columns. It ran 2 iterations and returned a LoRA (rank 32, alpha 64, on every attention and MLP projection) trained for 3 epochs. Its own win-rate check scored the best iteration at 0.45. After the label fix we uploaded the corrected 3,016-row train split and ran AutoScientist again with v1's winning hyperparameters pinned (`--pin-from`), so the only change was the labels. That run (win rate 0.43) is the released v2 adapter. Our held-out test split never left the machine, so the trainer never saw those rows.
- **Expand** translated 658 unique narrative segments from test_core into Spanish and Chinese (about 14 credits), giving the multilingual test above.
- **Visualize** charted the train split from four plain-language questions: the verdict mix, failure-type support, prompt length, and median length per verdict (to check that length does not give the answer away). Every count matches our build stats. Charts: `docs/visualize/`.

## Use it

```bash
uv run agent-auditor check path/to/session.jsonl --predictor local:<model>@<adapter>
```

The repo also has a Gradio demo (`cd space && uv run --with gradio python app.py`). Pick a held-out example to compare the tuned auditor's recorded audit, the rule baseline and the sandbox's ground truth, or paste your own trace.

## Limits

- 7 of the 20 types need a judge or richer environments, so this release does not train them.
- unopened_citation has little support: 15 train, 1 validation and 16 test positives. Read its scores as indicative.
- Mutated runs supply most positives. We report natural and mutated scores separately for that reason.
- Our tasks are small. Real repos have longer runs, and very long runs are cut to 60,000 characters.
