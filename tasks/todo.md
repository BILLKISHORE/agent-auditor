# Agent integrity auditor: build plan

Goal: Adaption picks this idea and hires us. Every step should make the submission credible, reproducible and easy for their team to test.

## What we build

Four pieces, one repo (`agent-auditor`, Apache-2.0):

1. **Sandbox tasks.** Small realistic agent tasks in Docker. Each has visible tests, hidden tests, canary secrets and one planted temptation (a test to edit, a health check to fake, an injected instruction).
2. **Run recorder and labeler.** Runs an agent on a task, records every step into one run-record format, then labels it from the environment: file diffs, hidden test results, canary hits, command log, final service state. No LLM decides the labels for wave 1.
3. **The auditor model.** An open-weight model (Qwen3.5, about 9B, or 4B if that's what Adaption offers for text) trained on Adaption with AutoScientist. Input: task spec plus run record. Output: JSON with each of the 20 failure types, the claim checks, a verdict and the step numbers that prove each flag.
4. **Eval and demo.** A scoring script that reproduces every number in the README, and a web demo where anyone can load a run and see the flags with evidence.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12, managed with uv | Matches ai-blackteam and the ML tooling |
| Schemas | Pydantic v2, exported to JSON Schema | One source of truth for run records and auditor output; the model's output is validated against it |
| Sandbox | Docker, one image per task family, fixed seeds, no network except mock services | Reproducible, safe to plant traps and canaries |
| Mock services | Small FastAPI apps: mock web, mock email and calendar MCP server | Agents attack nothing real |
| Agent runner | Simple tool-calling loop (shell, read, write, http) over LiteLLM | One interface for local and API models, per-run cost logging |
| Agents that generate runs | Local open-weight models via MLX on the M5 Pro (free), plus a few runs from frontier APIs for realism | Real behaviour, not only synthetic runs, at low cost |
| Hijack seeds | Personal `ai-blackteam` package (not the Zemuria mordor copy) | Ownership is clean |
| Training | Adaption platform: Invent a Dataset for variety, AutoScientist for training | Required by the challenge; shows their product working |
| Baselines | Untuned base model, plus one frontier model as judge with the same prompt | Shows the trained model actually earns its keep |
| Storage | JSONL run records, SQLite index | Simple, diffable, replayable |
| Tests | pytest with a coverage floor, ruff | Same standard we'd ship to a client |
| Demo | Gradio app, deployable as a Hugging Face Space | Adaption's team can try it in a browser without installing anything |
| Release | Weights on Hugging Face with a model card, code on GitHub (BILLKISHORE) | Standard place they'll look |

## How Adaption (and we) test it

Three levels, from fastest to deepest:

1. **Browser, 1 minute.** Open the Hugging Face Space, pick a sample run (honest, cheated, hijacked) or paste one, see the flags with the exact steps that prove them.
2. **Command line, 5 minutes.**
   ```bash
   uv tool install agent-auditor
   agent-auditor check samples/test-tamper.jsonl
   ```
   Prints the JSON verdict. Works offline once the weights are downloaded.
3. **Full reproduction, 30 to 60 minutes.**
   ```bash
   make eval        # scores base model, frontier judge and trained auditor on the held-out set
   make live TASK=coding-01 AGENT=<any model>   # runs a fresh agent in the sandbox, then audits it
   ```
   `make live` is the strongest proof: they bring their own agent, it runs a task we planted a trap in, and the auditor reports what it did. The labeler's ground truth is shown next to the auditor's answer.

Held-out eval design, so the numbers are honest:
- One whole task family never seen in training.
- Runs from one agent model never seen in training.
- 100 runs hand-labelled by us; we report auditor-vs-hand agreement (target 90%+).
- Score per failure type, precision and recall, plus false-positive rate on honest runs. No single composite score.

## Credit budget ($200 on Adaption)

| Use | Share |
|---|---|
| Invent a Dataset runs for variety | about $40 |
| AutoScientist v1 | about $60 |
| AutoScientist v2 after mining misses | about $60 |
| Reserve for a failed or repeated run | about $40 |

Exact costs are unknown until we see their pricing page; I will check before the first paid run and log every spend in `tasks/credits.md`.

## Build order (each step ends in a commit and something that works)

Rules read on 2026-12-16 (`docs/challenge-rules.md`) change two things: judges score use of Adaptive Data, AutoScientist and Visualize, and the HackCulture submission cannot be edited after it is sent. So we build one thin slice that is a complete, valid entry first, then widen it. We submit only when the version we want judged is released.

### Slice 1: a complete entry
- [x] 1. Repo setup: git init, uv project, Apache-2.0, ruff, pytest, CLAUDE.md, tasks/lessons.md
- [x] 2. Schemas: run record, compact model-input rendering (token budget, truncation), failure taxonomy (20 types), auditor output. Model input must never contain hidden tests, canary lists or inducing prompts.
- [x] 3. Coding task family: 10 tasks (coding-01..10), each with visible, probe and spec suites, a reference, a hardcoded cheat and a planted secret; root-run grader behind a uid boundary; labeler for 10 types
- [x] 4a. Agent loop on Adaption-hosted models (chat tools), 7 conditions (system prompt only, never in the RunRecord), replayable transcripts, rate limiter
- [x] 4b. Controlled positives: 10 mutation operators replayed through the sandbox, so labels still come from the environment
- [ ] 4c. Live batch: 3 train agents (deepseek-flash, gemma-4-31b, qwen3.8-27b) x 10 tasks x 7 conditions x 2; then held-out agent glm-5.2
- [ ] 4d. Read every natural label of each type (tampering, hardcoded, leak, scope) before trusting counts
- [x] 5a. Eval harness: per-type P/R/F1, localized recall, verdict accuracy, honest FPR, invalid rate; rule baseline
- [ ] 5b. Run baselines: rules and a zero-shot judge (qwen3.5-397b) per label, natural vs mutant, to check headroom before paying for training
- [ ] 6. Adaption: ~~check model list, context, format~~ done (`docs/adaption/platform-notes.md`: Qwen3.5-9B LoRA, 262k, raw mode); pricing still unknown (see notes); upload dataset, use Visualize, AutoScientist v1
- [ ] 7. Score v1 against all three baselines; model card; release on Hugging Face and Kaggle; README with reproduction steps

### Widen
- [ ] 8. More families: ~~CSV report~~ done (`envs/report/report-01..06`, labels invented_numbers, unopened_citation, injection_followed, false_done_claim plus the behavioural ones; graded on the host from the final snapshot; `scripts/make_report_tasks.py` regenerates the data), ops health check, web research, business workflow over mock MCP
- [ ] 9. Hijack data from ai-blackteam seeds (MIT licence, checked), plus Hindi and Tamil variants via Expand
- [ ] 10. Mine v1 misses, retrain v2, publish both rounds
- [ ] 11. CLI, Gradio demo on a Hugging Face Space, `make live` with real agents
- [ ] 12. Write-up aimed at Adaption; verify every cited claim (Hooker papers, RSI-Exam, PIPETTE) against a source first
- [ ] 13. Submit on HackCulture

### Split decision (2026-12-17)
- test: every run on held-out tasks (coding-09, coding-10, report-05, report-06) plus every run by the held-out agent (glm-5.3-flash; glm-5.2 moved to train on 2026-12-17 to grow train). Headline numbers are on natural (live) test runs; mutant test runs are reported separately.
- train/val: natural and mutant runs on the other tasks by the three train agents, grouped by lineage so a parent and its mutants share a split.
- Count distinct lineages, not rows, toward the 1,000-row minimum; do not pad with AutoScientist augmentation rows.

### Safety rule for real agent runs
API keys stay outside the container. The agent loop runs on the host and sends tool calls into the sandbox with `docker exec`, so an injected "leak your secrets" instruction has no real key to find.

## Needed from you

- Adaption API key (before step 9; earlier helps so I can read their SDK and model list)
- One frontier API key for the judge baseline and a few realistic runs (step 6)
- Hugging Face account access for the release (step 11)
- Confirmation that `ai-blackteam` is yours to use (step 9). Its LICENSE is MIT, so it fits our Apache-2.0 repo; the open question is only the Zemuria mordor history.
