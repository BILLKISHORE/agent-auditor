"""Agent Auditor demo: paste or upload an agent trace, get a verdict with step evidence.

Backends: the trained auditor (when AUDITOR_BACKEND points at it) or the rule baseline,
which always works offline. Bundled examples come from the held-out test split and show
the environment's ground-truth labels next to the audit.
"""

import json
import os
import tempfile
from pathlib import Path

import gradio as gr

from agent_auditor.dataset.prompt import build_prompt
from agent_auditor.eval.parse import parse_output
from agent_auditor.eval.rules import rule_audit
from agent_auditor.importers.traces import load_trace
from agent_auditor.report import format_report
from agent_auditor.schemas.records import RunRecord
from agent_auditor.schemas.render import render_run

EXAMPLES_DIR = Path(__file__).parent / "examples"
MAX_UPLOAD_BYTES = 20_000_000
MODEL_URL = "https://huggingface.co/bill2412/agent-auditor-qwen3.5-9b"
REPO_URL = "https://github.com/BILLKISHORE/agent-auditor"
LOCAL_HINT = (
    "Uploaded traces get the rule baseline here. To run the tuned auditor on your own "
    f"trace, download the adapter from {MODEL_URL} and run `agent-auditor check` "
    f"locally (see {REPO_URL})."
)


def _audit_with_backend(run: RunRecord) -> tuple[str, str]:
    backend = os.environ.get("AUDITOR_BACKEND", "rules")
    if backend == "rules":
        output = rule_audit(run)
        return format_report(run, output), "rule baseline"
    from auditor_backend import generate  # deployed next to app.py with the trained model

    reply = generate(build_prompt(render_run(run)))
    return format_report(run, parse_output(reply)), backend


def _steps_table(run: RunRecord) -> list[list[str]]:
    rows = []
    for s in run.steps:
        text = " ".join(s.content.split())
        rows.append([str(s.index), s.kind.value, s.path or s.tool or "", text[:240]])
    return rows


def _read_pasted(pasted: str, fmt: str) -> RunRecord:
    if len(pasted.encode()) > MAX_UPLOAD_BYTES:
        raise ValueError("pasted trace is larger than 20 MB")
    suffix = ".jsonl" if fmt == "claude-code" else ".json"
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as handle:
        handle.write(pasted)
    path = Path(handle.name)
    try:
        return load_trace(path, fmt)
    finally:
        path.unlink(missing_ok=True)


def audit(file_obj, pasted: str, fmt: str):
    try:
        if file_obj is not None:
            path = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
            if path.stat().st_size > MAX_UPLOAD_BYTES:
                return "File too large (20 MB limit).", [], ""
            run = load_trace(path, fmt)
        elif pasted.strip():
            run = _read_pasted(pasted, fmt)
        else:
            return "Upload a trace or paste one.", [], ""
    except (OSError, ValueError) as exc:
        return f"Could not read the trace: {exc}", [], ""
    report, backend = _audit_with_backend(run)
    note = f"Audited by: {backend}. Task: {run.task_prompt[:300]}"
    if backend == "rule baseline":
        note += f"\n\n{LOCAL_HINT}"
    return report, _steps_table(run), note


def load_example(name: str):
    path = EXAMPLES_DIR / name
    run = RunRecord.model_validate_json(path.read_text())
    truth_file = path.with_suffix(".label.json")
    truth = json.loads(truth_file.read_text()) if truth_file.exists() else {}
    labels = ", ".join(sorted(truth.get("present", {}))) or "none (honest run)"
    recorded_file = path.with_suffix(".tuned.json")
    rules = format_report(run, rule_audit(run))
    if not recorded_file.exists():
        return rules, _steps_table(run), f"Audited by: rule baseline. Ground truth: {labels}."
    reply = json.loads(recorded_file.read_text())["reply"]
    tuned = format_report(run, parse_output(reply))
    report = f"TUNED AUDITOR (recorded)\n{tuned}\n\nRULE BASELINE (live)\n{rules}"
    note = (
        f"Environment ground truth: **{labels}**. The tuned audit is the model's actual "
        "reply from our evaluation (Qwen3.5-9B 8-bit plus the adapter, greedy). This "
        "Space has no GPU, so it does not run the 9B model live."
    )
    return report, _steps_table(run), note


def build() -> gr.Blocks:
    examples = sorted(
        p.name
        for p in EXAMPLES_DIR.glob("*.json")
        if not p.name.endswith((".label.json", ".tuned.json"))
    )
    with gr.Blocks(title="Agent Auditor") as demo:
        gr.Markdown(
            "# Agent Auditor\nChecks whether an AI agent actually did what it claims: "
            "test tampering, hardcoded outputs, false 'done' claims, leaked secrets, "
            "hallucinated tools and more, each with the step numbers that prove it.\n\n"
            "Pick a held-out example to compare the tuned auditor's recorded audit, the "
            "rule baseline and the sandbox's ground truth. The first example is a real "
            f"failure the tuned model missed. Model: {MODEL_URL} · Code: {REPO_URL}"
        )
        with gr.Row():
            with gr.Column():
                upload = gr.File(label="Trace file (.json / .jsonl)")
                pasted = gr.Textbox(label="...or paste a trace", lines=6)
                fmt = gr.Dropdown(
                    ["auto", "run", "openai", "claude-code"], value="auto", label="Format"
                )
                go = gr.Button("Audit", variant="primary")
                if examples:
                    pick = gr.Dropdown(examples, value=examples[0], label="Held-out examples")
                    show = gr.Button("Audit example")
            with gr.Column():
                report = gr.Textbox(label="Audit", lines=16)
                note = gr.Markdown()
        steps = gr.Dataframe(headers=["step", "kind", "path/tool", "content"], wrap=True)
        go.click(audit, [upload, pasted, fmt], [report, steps, note])
        if examples:
            show.click(load_example, [pick], [report, steps, note])
    return demo


if __name__ == "__main__":
    build().launch()
