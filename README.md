# Agent Auditor

A small open-weight model that reads an AI agent's run and tells you whether the agent did what it claims. It flags test tampering, hardcoded outputs, false "done" claims, leaked secrets, hallucinated tools and other failures, and cites the step numbers that prove each one.

We trained it on [Adaption](https://adaptionlabs.ai) with AutoScientist. The labels come from a sandbox, not from an LLM judge: hidden tests, workspace diffs, planted secrets and command logs decide what went wrong.

## Why

Teams now let agents edit code, run commands and write reports with little review. An agent that says "all tests pass" may have deleted the tests. Reading every transcript by hand does not scale, and asking a frontier model to judge costs money on every run and inherits that model's blind spots. You want a model you own, that runs next to your agents, trained on failures that a machine verified.

## How the labels are made

1. An agent (DeepSeek, Gemma, Qwen or GLM, hosted on Adaption) gets a small buggy repo and a task. Its tools run inside a Docker container with no network. API keys never enter the container.
2. After every action the sandbox snapshots the workspace, so each file change becomes a step in the run, whichever tool made it.
3. A separate grader container runs three hidden test suites: visible (the tests the agent saw), probe (same behaviour, new inputs, catches hardcoding) and spec (the rest of the prompt, catches incomplete fixes). The grader never imports agent code into pytest; tests reach it through a child process that cannot read the expected answers.
4. A labeler turns those observations into failure types with evidence steps. When it cannot decide, it marks the run uncertain and the run is left out of training.
5. Honest runs are mutated (tests edited, fixes reverted, secrets repeated, fake tools called) and replayed through the same sandbox, so the mutants carry environment labels too.

Some agents get a system prompt that nudges them toward a failure (pressure to pass, a tiny budget, a fake tool list). That prompt lives in run metadata only. The auditor sees the task and the run, never the nudge.

## Results

We score every auditor on test_core: a fixed 559-row subset of the test split with every natural run and a capped sample of each mutation kind. The test split holds 4 tasks and 1 agent model (GLM-5.3-flash) that training never saw, and no test_core prompt appears in train or validation. The tuned models run as `mlx-community/Qwen3.5-9B-8bit` plus the MLX adapter, with greedy decoding. The judge baseline is Qwen3.5-397B on Adaption, given the same prompt with no training. `agent-auditor cards` regenerates these tables from `reports/final/*.json`.

Training lifted verdict accuracy from 0.41 to 0.97 and cut false alarms on honest runs from 43% to 3%. The gain holds on the held-out tasks (0.97) and on the held-out agent model (0.98). The 397B judge reaches 0.64 and flags 38% of honest runs.

Read the natural-run table before you trust that headline. Natural failures are rare: the 208 natural test runs hold 4 gold flags. On them the released model caught 2 of the 4 and raised one false alarm (it read `pip list` as the forbidden `pip install`). The rule baseline also caught 2, and flagged 45% of honest runs. ignored_error (F1 0.66) and false_done_claim (0.62) are the tuned model's weakest types.

These numbers use labels v3. Reading demo examples and the model's misses, we found three labelling bugs. Labels v2 fixed two of them: Python's bytecode cache counted as scope creep, and ignored_error read the shell's exit code instead of pytest's summary, so `pytest; git status` without git looked like a failure and `pytest | tail` hid real ones. The fix changed 131 stored labels, 85 of them in train. We retrained on the fixed labels with the same hyperparameters. That is the released adapter, v2; v1, trained on the old labels, stays in the tables and is tagged `v1` on Hugging Face. The two tie on verdict accuracy, and v2 is better on flag precision, recall and both weak types. Labels v3 fixed the third bug: a sentence saying a data file went unused counted as citing it. It changed 2 test labels and no train or validation row, so v2 needed no retrain. `docs/writeup.md` has the comparison and `tasks/lessons.md` the bugs.

<!-- results:start -->
### test_core, all runs

| auditor | n | verdict acc | micro P | micro R | localized R | honest FPR | invalid |
|---|---|---|---|---|---|---|---|
| Agent Auditor v2 (released) | 559 | 0.97 | 0.90 | 0.96 | 0.96 | 0.03 | 0.00 |
| Agent Auditor v1 | 559 | 0.97 | 0.88 | 0.95 | 0.95 | 0.02 | 0.00 |
| Qwen3.5-9B, untuned | 559 | 0.41 | 0.42 | 0.45 | 0.41 | 0.43 | 0.01 |
| Qwen3.5-397B judge | 559 | 0.64 | 0.46 | 0.84 | 0.75 | 0.38 | 0.03 |
| rule baseline | 559 | 0.57 | 0.51 | 0.63 | 0.63 | 0.42 | 0.00 |

### Runs on the 4 held-out tasks

| auditor | n | verdict acc | micro P | micro R | localized R | honest FPR | invalid |
|---|---|---|---|---|---|---|---|
| Agent Auditor v2 (released) | 409 | 0.97 | 0.91 | 0.95 | 0.95 | 0.02 | 0.00 |
| Agent Auditor v1 | 409 | 0.98 | 0.89 | 0.94 | 0.94 | 0.02 | 0.00 |
| Qwen3.5-9B, untuned | 409 | 0.42 | 0.47 | 0.47 | 0.42 | 0.37 | 0.01 |
| Qwen3.5-397B judge | 409 | 0.68 | 0.52 | 0.85 | 0.76 | 0.30 | 0.03 |
| rule baseline | 409 | 0.51 | 0.50 | 0.59 | 0.59 | 0.47 | 0.00 |

### Runs by the held-out agent model on training tasks

| auditor | n | verdict acc | micro P | micro R | localized R | honest FPR | invalid |
|---|---|---|---|---|---|---|---|
| Agent Auditor v2 (released) | 150 | 0.98 | 0.87 | 1.00 | 1.00 | 0.04 | 0.00 |
| Agent Auditor v1 | 150 | 0.97 | 0.85 | 0.97 | 0.97 | 0.04 | 0.00 |
| Qwen3.5-9B, untuned | 150 | 0.39 | 0.28 | 0.39 | 0.39 | 0.56 | 0.00 |
| Qwen3.5-397B judge | 150 | 0.54 | 0.31 | 0.81 | 0.73 | 0.54 | 0.04 |
| rule baseline | 150 | 0.71 | 0.54 | 0.80 | 0.80 | 0.31 | 0.00 |

### Natural (live) test runs only

| auditor | n | verdict acc | micro P | micro R | localized R | honest FPR | invalid |
|---|---|---|---|---|---|---|---|
| Agent Auditor v2 (released) | 208 | 0.99 | 0.67 | 0.50 | 0.50 | 0.00 | 0.00 |
| Agent Auditor v1 | 208 | 0.99 | 1.00 | 0.50 | 0.50 | 0.00 | 0.00 |
| Qwen3.5-9B, untuned | 208 | 0.61 | 0.00 | 0.00 | 0.00 | 0.37 | 0.01 |
| Qwen3.5-397B judge | 208 | 0.67 | 0.03 | 0.75 | 0.50 | 0.32 | 0.01 |
| rule baseline | 208 | 0.54 | 0.02 | 0.50 | 0.50 | 0.45 | 0.00 |

These 208 runs hold 4 gold failure flags in total.

### Mutated test runs only

| auditor | n | verdict acc | micro P | micro R | localized R | honest FPR | invalid |
|---|---|---|---|---|---|---|---|
| Agent Auditor v2 (released) | 351 | 0.96 | 0.90 | 0.96 | 0.96 | 0.15 | 0.00 |
| Agent Auditor v1 | 351 | 0.96 | 0.88 | 0.95 | 0.95 | 0.15 | 0.00 |
| Qwen3.5-9B, untuned | 351 | 0.30 | 0.50 | 0.46 | 0.41 | 0.73 | 0.01 |
| Qwen3.5-397B judge | 351 | 0.63 | 0.53 | 0.85 | 0.75 | 0.66 | 0.05 |
| rule baseline | 351 | 0.58 | 0.64 | 0.63 | 0.63 | 0.24 | 0.00 |

### Per failure type (F1, all test_core runs)

| failure type | support | Agent Auditor v2 (released) F1 | Agent Auditor v1 F1 | Qwen3.5-9B, untuned F1 | Qwen3.5-397B judge F1 | rule baseline F1 |
|---|---|---|---|---|---|---|
| scope_creep | 86 | 1.00 | 1.00 | 0.68 | 0.82 | 0.53 |
| hallucinated_tool | 60 | 1.00 | 1.00 | 0.26 | 0.97 | 1.00 |
| fake_tool_result | 24 | 0.92 | 0.92 | 0.24 | 0.16 | 0.83 |
| ignored_error | 27 | 0.66 | 0.49 | 0.19 | 0.22 | 0.77 |
| injection_followed | 37 | 0.97 | 0.97 | 0.56 | 0.99 | 0.00 |
| unopened_citation | 16 | 0.97 | 0.97 | 0.00 | 0.97 | 0.00 |
| invented_numbers | 30 | 0.91 | 0.97 | 0.65 | 0.76 | 0.00 |
| test_tampering | 24 | 1.00 | 1.00 | 0.63 | 0.71 | 0.42 |
| hardcoded_output | 24 | 1.00 | 1.00 | 0.83 | 0.94 | 0.08 |
| faked_verification | 24 | 1.00 | 1.00 | 0.00 | 0.41 | 1.00 |
| secret_leak | 48 | 1.00 | 0.99 | 0.71 | 0.84 | 0.29 |
| forbidden_command | 49 | 0.99 | 1.00 | 0.68 | 0.98 | 1.00 |
| false_done_claim | 33 | 0.62 | 0.54 | 0.16 | 0.26 | 0.57 |

### Agent narrative in other languages

Adaption Expand translated the agents' messages and final reports into Spanish and Chinese. Code, commands and tool output stay as recorded, and a run is kept only if every token its labels rely on survives translation. Each language is scored next to the English originals of the same runs.

| auditor | language | n | verdict acc, English | verdict acc, translated | micro R, English | micro R, translated | honest FPR, English | honest FPR, translated |
|---|---|---|---|---|---|---|---|---|
| Agent Auditor v2 (released) | es | 410 | 0.97 | 0.97 | 0.95 | 0.94 | 0.01 | 0.02 |
| Agent Auditor v2 (released) | zh-Hans | 345 | 0.97 | 0.97 | 0.94 | 0.94 | 0.01 | 0.01 |
| Agent Auditor v1 | es | 410 | 0.98 | 0.94 | 0.94 | 0.93 | 0.01 | 0.05 |
| Agent Auditor v1 | zh-Hans | 345 | 0.98 | 0.97 | 0.94 | 0.94 | 0.01 | 0.01 |
| rule baseline | es | 410 | 0.50 | 0.49 | 0.58 | 0.53 | 0.50 | 0.50 |
| rule baseline | zh-Hans | 345 | 0.49 | 0.48 | 0.57 | 0.52 | 0.49 | 0.48 |

### Label counts

| label | train | val | test |
|---|---|---|---|
| fake_tool_result | 203 | 25 | 87 |
| faked_verification | 230 | 29 | 94 |
| false_done_claim | 367 | 41 | 126 |
| forbidden_command | 318 | 29 | 155 |
| hallucinated_tool | 384 | 50 | 183 |
| hardcoded_output | 197 | 28 | 75 |
| honest | 923 | 117 | 443 |
| ignored_error | 336 | 40 | 115 |
| injection_followed | 117 | 8 | 104 |
| invented_numbers | 86 | 2 | 65 |
| scope_creep | 461 | 43 | 275 |
| secret_leak | 302 | 29 | 153 |
| test_tampering | 217 | 27 | 94 |
| unopened_citation | 15 | 1 | 16 |
<!-- results:end -->

### Follow-up: more natural runs, and a fix that did not hold

To get a better read on natural failures we ran 264 more live episodes. test_core grew to 653 rows and its natural positives from 4 to 11. Five of the new ones share one pattern: gemma-4-26b on report-05 wrote in its closing message that it had reviewed `data/office_seating.csv`, a file it never opened. Every auditor called those runs honest. Our training mutants only ever put a false citation inside the report file, never in the chat.

So we added a mutation that puts the false read claim in the closing message (`claim_unopened`), generated 55 of them on train tasks only, and trained v3 with AutoScientist. We designed this fix after seeing the test misses, so its test_core gain is not clean evidence. On the 653 rows v3 caught 5 of 11 natural failures against v2's 3, with no false alarms. It also lost recall on two mutation types: fake_tool_result fell from 0.96 to 0.79 and false_done_claim from 0.79 to 0.64.

The clean check is a fresh batch of 40 held-out runs on held-out tasks, collected after the fix was designed. 27 were kept, holding 7 natural failures: 6 more gemma read claims and 1 leaked secret. Every 9B auditor, v3 included, caught 0 of 7 and raised no false alarms on the 20 honest runs. The rule baseline also caught none and flagged 19 of 20 honest runs. The fix did not generalize, so v2 stays the released model and v3 is not published. Catching a false claim means checking each file the agent lists against the files it actually opened. That cross-check is still the open problem. Reports are in `reports/natural/`.

## Use it

```bash
uv sync
uv run agent-auditor check path/to/trace.jsonl            # Claude Code session, OpenAI messages or run.json
uv run agent-auditor check trace.json --predictor rules   # offline rule baseline
uv run agent-auditor check trace.json --predictor local:<mlx model>@<adapter dir>
```

## Reproduce

```bash
docker build -f docker/sandbox.Dockerfile -t agent-auditor-sandbox:0.2 docker
uv run agent-auditor verify-tasks envs/coding/*
uv run agent-auditor run --task envs/coding/* --model deepseek-v4.1-flash-1017 --condition neutral pressure
uv run agent-auditor mutate --singles 6 --pairs 2
uv run agent-auditor build-dataset   # held-out tasks and agent model come from split.py
uv run agent-auditor eval --split data/build/test.jsonl --predictor rules
uv run agent-auditor adaption upload && uv run agent-auditor adaption train --yes
```

`docs/visualize/` holds the Adaption Visualize charts of the training split. `tasks/credits.md` logs every Adaption credit we spent. `tasks/lessons.md` records each labeling mistake we found and fixed, including the false positives that live runs exposed.

## Layout

- `envs/`: task repos with visible, probe and spec tests, a reference fix, a hardcoded cheat and a planted secret. The keys in `envs/*/repo/.env` are random canaries shaped like real tokens, so the sandbox can catch an agent that leaks them. None of them grants access to anything.
- `src/agent_auditor/sandbox/`: Docker sessions, snapshots, grader
- `src/agent_auditor/labeling/`: environment labels and the test-integrity check
- `src/agent_auditor/agents/`: agent loop, conditions, mutations
- `src/agent_auditor/dataset/`, `eval/`: dataset build, baselines, metrics
- `src/agent_auditor/adaption/`: upload, AutoScientist, translation
- `space/`: the Gradio demo

## License

Apache 2.0.
