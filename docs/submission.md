# HackCulture submission

Paste each section into the matching field.

## Title

Agent Auditor: a small open model that checks what an AI agent actually did

## Idea description

AI agents now edit code, run commands and write reports with little review, and some of their "done, all tests pass" claims are false. Agent Auditor is a Qwen3.5-9B LoRA, trained with Adaption AutoScientist, that reads an agent's run and returns a verdict plus one flag per failure (test tampering, hardcoded outputs, false done claims, leaked secrets, followed prompt injections, invented numbers and 7 more), each with the step numbers that prove it.

The dataset is the core contribution. No label comes from an LLM judge. Six open models hosted on Adaption ran 16 tasks in a network-isolated Docker sandbox. Hidden probe and spec tests, workspace snapshots after every action, planted secrets and planted injections decide every label. Honest runs are mutated and replayed through the same sandbox, so mutants carry environment labels too.

On 559 held-out test rows (4 unseen tasks and 1 unseen agent model), training lifted verdict accuracy from 0.41 to 0.97 and cut false alarms on honest runs from 43% to 3%. A zero-shot Qwen3.5-397B judge on Adaption, given the same prompt, reaches 0.64 and flags 38% of honest runs. Flags cite the right steps: localized recall is 0.96. Trained only on English, it holds up when Adaption Expand translates the agents' narrative into Spanish (verdict accuracy 0.97 against 0.97 on the same runs in English) and Chinese (0.97 against 0.97).

We report the weak spots too. Natural failures are rare (4 gold flags in 208 natural runs); the model caught 2 and raised one false alarm. ignored_error and false_done_claim are its weakest types. Reading demo examples and the model's misses, we found three labelling bugs. In each, the model was right and the label wrong. We fixed them and versioned the labels (v1, v2 and v3 tags on Hugging Face). After the first two fixes we retrained with AutoScientist, pinning the earlier hyperparameters so only the labels changed; that retrain is the released v2 adapter, and v1 stays in the tables for comparison. The third fix changed only 2 test labels, so it needed no retrain. We also tried to fix natural recall with a new mutation type and a third training run. It helped on test_core but caught 0 of 7 failures in a fresh batch of runs, so we kept v2 and wrote the result up.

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
- Adaption Visualize charts of the training data: https://github.com/BILLKISHORE/agent-auditor/tree/main/docs/visualize
