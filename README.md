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

Numbers below come from `reports/*.json`, regenerated with `agent-auditor cards`. The test split holds tasks and an agent model that never appear in training.

<!-- results:start -->
Results are added when the evaluation finishes.
<!-- results:end -->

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

`tasks/credits.md` logs every Adaption credit we spent. `tasks/lessons.md` records each labeling mistake we found and fixed, including the false positives that live runs exposed.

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
