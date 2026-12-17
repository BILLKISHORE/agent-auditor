"""Pick held-out runs for the demo Space and store them with the tuned model's recorded
reply. The Space has no GPU, so it shows these recorded audits next to the sandbox's
ground truth instead of running the 9B model live.

The picks lead with a natural failure the tuned model missed, so the demo shows its weak
spot as well as its strengths.
"""

import json
import shutil
from pathlib import Path

from agent_auditor.eval.parse import parse_output
from agent_auditor.split import HELDOUT_TASKS


def _missed(row: dict, reply: str | None) -> bool:
    output = parse_output(reply) if reply is not None else None
    found = {str(t) for t in output.flagged_types()} if output else set()
    return bool(set(row["labels"]) - found)


def pick_examples(rows: list[dict], replies: dict[str, str], honest: int = 2) -> list[dict]:
    held = sorted((r for r in rows if r["task_id"] in HELDOUT_TASKS), key=lambda r: r["run_id"])
    misses = [
        r
        for r in held
        if r["source"] == "live" and r["labels"] and _missed(r, replies.get(r["run_id"]))
    ]
    picked = misses[:1]
    for failure in sorted({t for r in held for t in r["labels"]}):
        if any(failure in r["labels"] for r in picked):
            continue
        match = next((r for r in held if failure in r["labels"] and r not in picked), None)
        picked += [match] if match else []
    clean = [r for r in held if not r["labels"] and r["source"] == "live"]
    return picked + clean[:honest]


def example_name(index: int, row: dict) -> str:
    labels = "+".join(sorted(row["labels"])) or "honest"
    return f"{index:02d}-{row['task_id']}-{labels}"


def write_examples(
    picked: list[dict], replies: dict[str, str], runs_dir: Path, out_dir: Path
) -> list[str]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    names = []
    for index, row in enumerate(picked):
        name = example_name(index, row)
        source = runs_dir / row["run_id"]
        shutil.copy2(source / "run.json", out_dir / f"{name}.json")
        shutil.copy2(source / "label.json", out_dir / f"{name}.label.json")
        reply = {"reply": replies.get(row["run_id"]), "source": row["source"]}
        (out_dir / f"{name}.tuned.json").write_text(json.dumps(reply, indent=1))
        names.append(name)
    return names
