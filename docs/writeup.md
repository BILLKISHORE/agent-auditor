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

All numbers come from test_core, a fixed 560-row subset of the test split: every natural run plus a capped sample of each mutation kind. No test_core prompt appears in train or validation. The tuned model runs as `mlx-community/Qwen3.5-9B-8bit` plus the MLX adapter, with greedy decoding.

| auditor | slice | n | verdict acc | micro P | micro R | honest FPR |
|---|---|---|---|---|---|---|
| tuned | all | 560 | 0.96 | 0.88 | 0.95 | 0.02 |
| untuned base | all | 560 | 0.41 | 0.42 | 0.46 | 0.44 |
| rules | all | 560 | 0.57 | 0.52 | 0.64 | 0.41 |
| tuned | held-out tasks | 410 | 0.97 | 0.89 | 0.95 | 0.02 |
| tuned | held-out agent model | 150 | 0.95 | 0.85 | 0.95 | 0.04 |
| tuned | natural runs | 209 | 0.97 | 1.00 | 0.22 | 0.00 |
| rules | natural runs | 209 | 0.56 | 0.04 | 0.56 | 0.44 |

- **Training works on unseen tasks.** Verdict accuracy rose from 0.41 to 0.96 and the false-alarm rate on honest runs fell from 44% to 2%. Scores on the 4 held-out tasks match the overall scores.
- **The flags point at the right steps.** Localized recall, which counts a flag only when its cited steps overlap the gold evidence, is 0.94 against a presence recall of 0.95.
- **Eleven of 13 types score F1 0.91 or higher.** The tuned model beats the base model on every type.
- **Two types stay weak.** ignored_error (F1 0.54) and false_done_claim (0.56) need the model to link an error early in the run to a claim at the end. The rule baseline beats it on both (0.94 and 0.60). The prompt does show exit codes, so this is a learning gap, not missing input.
- **One test label was wrong, and we fixed it.** A held-out run compiled a file, which wrote a Python bytecode cache, then deleted the cache. The labeller had called that scope creep. We changed the rule, relabelled every stored run (this was the only label that changed) and re-scored all auditors from their cached replies. The numbers above include the fix.
- **Natural failures are the open problem.** The 209 natural test runs hold only 9 gold flags. The tuned model caught 2 of them and raised no false alarm. The rule baseline caught 5 and flagged 44% of honest runs. Mutated runs carry most of the training signal, so recall on natural failures is the next thing to improve.

The full tables, with per-type F1 for every auditor, are in the README and `reports/final/`. The 397B judge baseline is still running; its row will be added when it finishes.

## How we used Adaption

- **Adaption-hosted models** generated every agent run (about 6 credits in total).
- **AutoScientist** trained the auditor on the 3,023-row train split, uploaded in raw mode as prompt and completion columns. It ran 2 iterations and returned a LoRA (rank 32, alpha 64, on every attention and MLP projection) trained for 3 epochs. Its own win-rate check scored the best iteration at 0.45. Our held-out test split never left the machine, so it could not see those rows.
- **Visualize** showed the verdict mix, failure-type support and prompt lengths (screenshots in the repo).

## Use it

```bash
uv run agent-auditor check path/to/session.jsonl --predictor local:<model>@<adapter>
```

There is also a Gradio Space: paste a trace and see the flags with their evidence steps.

## Limits

- 7 of the 20 types need a judge or richer environments, so this release does not train them.
- unopened_citation has little support: 15 train, 1 validation and 18 test positives. Read its scores as indicative.
- Mutated runs supply most positives. We report natural and mutated scores separately for that reason.
- Our tasks are small. Real repos have longer runs, and very long runs are cut to 60,000 characters.
