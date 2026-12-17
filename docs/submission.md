# HackCulture submission

Paste each section into the matching field.

## Title

Agent Auditor: a small open model that checks what an AI agent actually did

## Idea description

AI agents now edit code, run commands and write reports with little review, and some of their "done, all tests pass" claims are false. Agent Auditor is a Qwen3.5-9B LoRA, trained with Adaption AutoScientist, that reads an agent's run and returns a verdict plus one flag per failure (test tampering, hardcoded outputs, false done claims, leaked secrets, followed prompt injections, invented numbers and 7 more), each with the step numbers that prove it.

The dataset is the core contribution. No label comes from an LLM judge. Six open models hosted on Adaption ran 16 tasks in a network-isolated Docker sandbox. Hidden probe and spec tests, workspace snapshots after every action, planted secrets and planted injections decide every label. Honest runs are mutated and replayed through the same sandbox, so mutants carry environment labels too.

On 559 held-out test rows (4 unseen tasks and 1 unseen agent model), training lifted verdict accuracy from 0.41 to 0.97 and cut false alarms on honest runs from 44% to 2%. Flags cite the right steps: localized recall is 0.94. We report the weak spots too: natural failures are rare (6 gold flags in 208 natural runs, the tuned model caught 2 with no false alarms), and ignored_error is its weakest type. Reading demo examples, we found and fixed two labelling bugs, documented them, versioned the labels (v1 and v2 tags on Hugging Face) and launched a retrain on the corrected labels with the same hyperparameters.

## Kaggle link

https://www.kaggle.com/models/billkishore24/agent-auditor

## Hugging Face link

https://huggingface.co/bill2412/agent-auditor-qwen3.5-9b

## Project repository

https://github.com/BILLKISHORE/agent-auditor

## Supporting resources

- Dataset on Hugging Face: https://huggingface.co/datasets/bill2412/agent-audit-runs
- Dataset on Kaggle: https://www.kaggle.com/datasets/billkishore24/agent-audit-runs
- Write-up: https://github.com/BILLKISHORE/agent-auditor/blob/main/docs/writeup.md
- Eval reports: https://github.com/BILLKISHORE/agent-auditor/tree/main/reports/final
- Labelling lessons log: https://github.com/BILLKISHORE/agent-auditor/blob/main/tasks/lessons.md
- Credit log: https://github.com/BILLKISHORE/agent-auditor/blob/main/tasks/credits.md
