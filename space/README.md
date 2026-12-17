---
title: Agent Auditor
emoji: 🔎
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
license: apache-2.0
short_description: Flags AI agent failures with the steps that prove them
models:
- bill2412/agent-auditor-qwen3.5-9b
datasets:
- bill2412/agent-audit-runs
---

# Agent Auditor demo

Pick a held-out example to compare three things on the same agent run: the tuned auditor's recorded audit, a live rule-baseline audit and the ground truth from the sandbox. The first example is a real failure the tuned model missed.

This Space runs on CPU, so it does not run the 9B model live. Uploaded or pasted traces get the rule baseline. To run the tuned auditor on your own traces, see the [model card](https://huggingface.co/bill2412/agent-auditor-qwen3.5-9b) and the [code](https://github.com/BILLKISHORE/agent-auditor).
