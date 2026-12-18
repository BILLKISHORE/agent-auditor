"""agent-auditor command line."""

import argparse
import logging
import sys
from pathlib import Path

from agent_auditor.agents.conditions import Condition
from agent_auditor.split import HELDOUT_MODELS, HELDOUT_TASKS

ROOT = Path(__file__).resolve().parents[2]


def _adaption_client():  # pragma: no cover - needs network and a key
    from adaption import Adaption
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    return Adaption(max_retries=6, timeout=180)


def _cmd_run(args: argparse.Namespace) -> int:  # pragma: no cover - live runs
    from agent_auditor.agents.batch import log_credit_spend, plan_jobs, run_batch
    from agent_auditor.agents.chat import ChatPolicy
    from agent_auditor.agents.ratelimit import RateLimitedClient, SlidingWindowLimiter
    from agent_auditor.families import load_task
    from agent_auditor.sandbox.backend import DockerBackend

    client = RateLimitedClient(_adaption_client(), SlidingWindowLimiter(args.requests_per_minute))
    tasks = [load_task(Path(t)) for t in args.task]
    conditions = [Condition(c) for c in args.condition]
    jobs = plan_jobs(tasks, args.model, conditions, args.repeats, args.shuffle)
    result = run_batch(
        jobs,
        lambda model: ChatPolicy(client, model, temperature=args.temperature),
        DockerBackend(),
        Path(args.runs_dir),
        workers=args.workers,
        max_turns=args.max_turns,
    )
    log_credit_spend(ROOT / "tasks" / "credits.md", f"agent runs ({','.join(args.model)})", result)
    sys.stdout.write(
        f"saved {len(result.saved)} runs, {result.failed} failed, ~{result.credits:.4f} credits\n"
    )
    return 0 if not result.failed else 1


def _cmd_verify(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    from agent_auditor.envs.verify import main as verify_main

    return verify_main(args.task)


EXPAND_STATE = ROOT / "data" / "adaption" / "expand.json"
EXPAND_DIR = ROOT / "data" / "expand"


def _cmd_expand(args: argparse.Namespace) -> int:  # pragma: no cover - network
    """Translate test_core narratives with Adaption Expand and build an eval split."""
    import json

    from agent_auditor.adaption import expand, pipeline

    state = json.loads(EXPAND_STATE.read_text()) if EXPAND_STATE.exists() else {}
    save = lambda **kw: EXPAND_STATE.write_text(json.dumps(state | kw, indent=1))  # noqa: E731
    EXPAND_DIR.mkdir(parents=True, exist_ok=True)
    split, runs = Path(args.split), Path(args.runs_dir)
    client = _adaption_client() if args.action != "build" else None
    if args.action == "upload":
        out = EXPAND_DIR / "segments.jsonl"
        count = expand.export_segments(split, runs, out)
        dataset_id = pipeline.upload_dataset(client, out)
        save(source_dataset=dataset_id, segments=count)
        _ledger(f"expand source upload ({count} narrative segments, raw mode)", "0 expected")
    elif args.action in ("estimate", "translate"):
        is_estimate = args.action == "estimate"
        result = expand.request_translation(
            client, state["source_dataset"], args.languages, estimate=is_estimate
        )
        sys.stdout.write(json.dumps(result, indent=1, default=str) + "\n")
        if not is_estimate:
            save(translated_dataset=result["dataset_id"], languages=args.languages)
            credits = result["estimated_credits_consumed"]
            _ledger(f"Expand translate to {','.join(args.languages)}", f"{credits} (estimated)")
    elif args.action == "download":
        client.datasets.wait_for_completion(state["translated_dataset"])
        body = client.datasets.download(state["translated_dataset"], file_format="csv")
        (EXPAND_DIR / "translated.csv").write_bytes(body.read())
        sys.stdout.write(f"saved {EXPAND_DIR / 'translated.csv'}\n")
    elif args.action == "build":
        return _expand_build(args, state, split, runs)
    return 0


def _expand_build(args: argparse.Namespace, state: dict, split: Path, runs: Path) -> int:
    import json

    from agent_auditor.adaption import expand
    from agent_auditor.adaption.multilingual import table_translator, translations_from_csv
    from agent_auditor.dataset.build import SplitConfig
    from agent_auditor.labeling.relabel import find_task
    from agent_auditor.split import HELDOUT_MODELS, HELDOUT_TASKS

    table = translations_from_csv((EXPAND_DIR / "translated.csv").read_text())
    # Expand names the languages itself (zh comes back as zh-Hans)
    languages = sorted({code for variants in table.values() for code in variants})
    task_ids = {json.loads(line)["task_id"] for line in split.read_text().splitlines() if line}
    canaries = {t: tuple(find_task(ROOT / "envs", t).canaries) for t in task_ids}
    config = SplitConfig(test_tasks=HELDOUT_TASKS, test_models=HELDOUT_MODELS)
    counts = expand.build_translated_split(
        split, runs, table_translator(table), languages, canaries,
        ROOT / "runs_translated", ROOT / "data" / "build" / "test_core_translated.jsonl", config,
    )  # fmt: skip
    sys.stdout.write(json.dumps(counts, indent=1) + "\n")
    return 0


def _cmd_relabel(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    from agent_auditor.labeling.relabel import relabel_runs

    for run_id, before, after in relabel_runs(Path(args.runs_dir), ROOT / "envs"):
        sys.stdout.write(f"{run_id}: {sorted(before)} -> {sorted(after)}\n")
    return 0


def _cmd_mutate(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    from agent_auditor.agents.mutate_batch import (
        load_parents,
        plan_mutations,
        plan_targeted,
        replayed,
        run_mutations,
    )
    from agent_auditor.sandbox.backend import DockerBackend

    if bool(args.ops) != bool(args.tasks):
        sys.stderr.write("--ops and --tasks go together\n")
        return 2
    runs_dir = Path(args.runs_dir)
    parents = load_parents(runs_dir)
    done = replayed(runs_dir)
    if args.ops:
        jobs = plan_targeted(parents, tuple(args.ops), set(args.tasks), args.seed, done)
    else:
        jobs = plan_mutations(parents, args.singles, args.pairs, args.seed, done)
    saved, skipped = run_mutations(jobs, ROOT / "envs", DockerBackend(), runs_dir, args.workers)
    sys.stdout.write(f"{len(parents)} honest parents, {len(saved)} mutants, {skipped} skipped\n")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    import json

    from agent_auditor.dataset.build import SplitConfig, build_dataset

    config = SplitConfig(
        test_tasks=frozenset(args.test_tasks),
        test_models=frozenset(args.test_models),
        val_fraction=args.val_fraction,
    )
    build_dataset(Path(args.runs_dir), Path(args.out), config)
    sys.stdout.write((Path(args.out) / "stats.json").read_text() + "\n")
    return 0 if json.loads((Path(args.out) / "stats.json").read_text())["rows"] else 1


def _predictor(spec: str, rpm: int = 8):  # pragma: no cover - needs network for judges
    from agent_auditor.eval.predictors import ChatJudgePredictor, RulePredictor

    if spec == "rules":
        return RulePredictor()
    if spec.startswith("judge:"):
        from agent_auditor.agents.ratelimit import RateLimitedClient, SlidingWindowLimiter

        client = RateLimitedClient(_adaption_client(), SlidingWindowLimiter(rpm))
        return ChatJudgePredictor(client, spec.removeprefix("judge:"))
    if spec.startswith("local:"):
        from agent_auditor.local.mlx_predictor import from_spec

        return from_spec(spec)
    raise SystemExit(f"unknown predictor {spec!r}")


def _cmd_eval(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    import json

    from agent_auditor.eval.runner import evaluate

    result = evaluate(
        Path(args.split),
        Path(args.runs_dir),
        _predictor(args.predictor),
        Path(args.out),
        args.workers,
    )
    sys.stdout.write(json.dumps(result["breakdown"]["all"], indent=1) + "\n")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    import json

    from agent_auditor.dataset.prompt import build_prompt
    from agent_auditor.eval.parse import parse_output
    from agent_auditor.importers.traces import load_trace
    from agent_auditor.report import format_report
    from agent_auditor.schemas.render import render_run

    try:
        run = load_trace(Path(args.trace), args.format)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"could not read {args.trace}: {exc}\n")
        return 2
    reply = _predictor(args.predictor).predict(build_prompt(render_run(run)), run)
    output = parse_output(reply)
    if args.json:
        payload = output.model_dump(mode="json") if output else {"error": "invalid output"}
        sys.stdout.write(json.dumps(payload, indent=1) + "\n")
    else:
        sys.stdout.write(format_report(run, output) + "\n")
    return 0 if output is not None else 2


STATE_FILE = ROOT / "data" / "adaption" / "state.json"


def _state() -> dict:
    import json

    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def _save_state(**updates: str) -> dict:
    import json

    state = _state() | updates
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1))
    return state


def _ledger(what: str, credits: str) -> None:
    from datetime import UTC, datetime

    ledger = ROOT / "tasks" / "credits.md"
    with ledger.open("a") as handle:
        handle.write(f"| {datetime.now(UTC).date().isoformat()} | {what} | 1 | {credits} |\n")


def _cmd_adaption(args: argparse.Namespace) -> int:  # pragma: no cover - network
    import json

    from agent_auditor.adaption import pipeline

    client = _adaption_client()
    state = _state()
    if args.action == "upload":
        out = Path(args.split).with_suffix(".upload.jsonl")
        rows = pipeline.export_for_upload(Path(args.split), out)
        dataset_id = pipeline.upload_dataset(client, out)
        _save_state(dataset_id=dataset_id, uploaded_rows=str(rows), split=str(args.split))
        _ledger(f"dataset upload ({rows} rows, raw mode)", "0 expected (raw mode)")
        sys.stdout.write(f"dataset {dataset_id} ({rows} rows)\n")
    elif args.action == "recommend":
        hp = pipeline.recommend(client, state["dataset_id"], args.model)
        sys.stdout.write(json.dumps(hp, indent=1, default=str) + "\n")
    elif args.action == "train":
        if not args.yes:
            sys.stderr.write("training spends credits; rerun with --yes to launch\n")
            return 2
        pinned = pipeline.pinned_hyperparams(client, args.pin_from) if args.pin_from else None
        run = pipeline.launch(client, state["dataset_id"], args.model, args.max_iterations, pinned)
        _save_state(experiment_id=run.experiment_id, model=args.model)
        _ledger(f"AutoScientist launch {run.experiment_id} on {args.model}", "see dashboard")
        sys.stdout.write(f"experiment {run.experiment_id}\n")
    elif args.action == "status":
        sys.stdout.write(
            json.dumps(
                client.autoscientist.get(state["experiment_id"]).to_dict(), indent=1, default=str
            )
            + "\n"
        )
    elif args.action == "wait":
        result = pipeline.wait(client, state["experiment_id"])
        sys.stdout.write(json.dumps(result, indent=1, default=str) + "\n")
    elif args.action == "download":
        path = pipeline.download(client, state["experiment_id"], Path(args.dest))
        _save_state(adapter_dir=str(path))
        sys.stdout.write(f"adapter extracted to {path}\n")
    return 0


def _cmd_cards(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    import json

    from agent_auditor.release.cards import (
        fill_readme,
        load_reports,
        paired_reports,
        results_section,
    )

    reports = load_reports(sorted(Path(args.reports).glob(f"*__{args.split}.json")))
    stats_file = Path(args.stats)
    stats = json.loads(stats_file.read_text()) if stats_file.exists() else None
    readme = ROOT / "README.md"
    paired = paired_reports(Path(args.reports), args.split)
    section = results_section(reports, stats, paired)
    readme.write_text(fill_readme(readme.read_text(), section))
    sys.stdout.write(f"README results updated from {len(reports)} reports\n")
    return 0


def _cmd_paired(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    import json

    from agent_auditor.agents.artifacts import load
    from agent_auditor.eval.paired import paired_language_scores
    from agent_auditor.eval.parse import parse_output

    def scorer(split: Path, runs_dir: Path):
        preds = Path(args.reports) / "preds" / args.predictor / split.stem

        def score(row: dict):
            gold = load(runs_dir / row["run_id"]).label.present
            reply = preds / f"{row['run_id']}.txt"
            if not reply.exists():
                raise FileNotFoundError(f"no cached reply {reply}; run eval on {split} first")
            return gold, parse_output(reply.read_text())

        return score

    source, translated = Path(args.source), Path(args.translated)
    rows = [
        [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        for f in (source, translated)
    ]
    scores = paired_language_scores(
        rows[0],
        rows[1],
        scorer(source, Path(args.runs_dir)),
        scorer(translated, Path(args.translated_runs_dir)),
    )
    out = Path(args.reports) / f"{args.predictor}__{translated.stem}_paired.json"
    out.write_text(json.dumps({"predictor": args.predictor, "languages": scores}, indent=1))
    for language, pair in scores.items():
        en, tr = pair["english"], pair["translated"]
        sys.stdout.write(
            f"{language}: n={tr['n']} verdict {en['verdict_accuracy']} -> "
            f"{tr['verdict_accuracy']}, honest FPR {en['honest_false_positive_rate']} -> "
            f"{tr['honest_false_positive_rate']}\n"
        )
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:  # pragma: no cover - network
    from agent_auditor.release import publish

    out = Path(args.out) / args.what
    if args.what == "dataset":
        bundle = publish.build_dataset_bundle(Path(args.build), out)
    else:
        if not args.adapter:
            sys.stderr.write("--adapter is required to publish the model\n")
            return 2
        from agent_auditor.dataset.prompt import INSTRUCTION
        from agent_auditor.release.cards import load_reports, paired_reports, results_section

        reports = load_reports(sorted(Path(args.reports).glob(f"*__{args.split}.json")))
        mlx = Path(args.mlx_adapter) if args.mlx_adapter else None
        on_hf, on_kaggle = "hf" in args.to, "kaggle" in args.to
        hubs = publish.Hubs(
            hf_model=args.hf_repo if on_hf else None,
            hf_dataset=args.hf_dataset if on_hf else None,
            kaggle_model=args.kaggle_model if on_kaggle else None,
            kaggle_dataset=args.kaggle_dataset if on_kaggle else None,
        )
        results_md = results_section(reports, None, paired_reports(Path(args.reports), args.split))
        bundle = publish.build_model_bundle(
            Path(args.adapter), out, args.hf_repo.split("/")[-1],
            results_md, hubs, INSTRUCTION, mlx_dir=mlx,
            trained_labels=args.trained_labels,
        )  # fmt: skip
    sys.stdout.write(f"{args.what} bundle at {bundle.folder}: {', '.join(bundle.files)}\n")
    if not args.push:
        sys.stdout.write("dry run; pass --push to upload\n")
        return 0
    for target in args.to:
        if target == "hf":
            repo, kind = (args.hf_dataset, "dataset") if args.what == "dataset" else (
                args.hf_repo, "model")  # fmt: skip
            sys.stdout.write(f"hf: {publish.push_hf(bundle, repo, kind)}\n")
        elif args.what == "dataset":
            publish.push_kaggle_dataset(
                bundle, args.kaggle_dataset, "Agent Audit Runs",
                "AI agent runs with sandbox-derived failure labels and step evidence",
            )  # fmt: skip
            sys.stdout.write(f"kaggle: https://www.kaggle.com/datasets/{args.kaggle_dataset}\n")
        else:
            publish.push_kaggle_model(
                bundle, args.kaggle_model, "Agent Auditor",
                "Qwen3.5-9B LoRA that flags AI agent failures with step evidence",
            )  # fmt: skip
            sys.stdout.write(f"kaggle: https://www.kaggle.com/models/{args.kaggle_model}\n")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:  # pragma: no cover - needs model files
    import json

    from mlx.utils import tree_flatten
    from mlx_lm import load

    from agent_auditor.local import convert
    from agent_auditor.local.mlx_predictor import MLXPredictor

    base_model, _ = load(args.model)
    names = [n for n, _ in tree_flatten(base_model.parameters())]
    prefix = convert.mlx_layer_prefix(names)
    total = len({n.split("layers.")[1].split(".")[0] for n in names if "layers." in n})
    tensors, config = convert.load_peft(Path(args.peft))
    converted = convert.convert_tensors(tensors, config, prefix)
    convert.check_layers_cover_tail(converted.layers, total)
    convert.write_mlx_adapter(converted, Path(args.out))
    tuned = MLXPredictor(args.model, args.out)
    tuned._ensure_loaded()
    count = convert.verify_applied(tuned._model, converted)
    row = json.loads(Path(args.probe).read_text().splitlines()[0])
    base_reply = MLXPredictor(args.model).predict(row["prompt"], None)
    tuned_reply = tuned.predict(row["prompt"], None)
    sys.stdout.write(f"{count} LoRA tensors applied on {len(converted.layers)} layers\n")
    sys.stdout.write(f"base:  {base_reply[:200]}\ntuned: {tuned_reply[:200]}\n")
    if base_reply == tuned_reply:
        sys.stderr.write("tuned output equals base output: adapter may not be applied\n")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-auditor")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run agents on tasks in the sandbox and label the runs.")
    run.add_argument("--task", nargs="+", required=True, help="Task directories.")
    run.add_argument("--model", nargs="+", required=True, help="Adaption model ids.")
    run.add_argument(
        "--condition", nargs="+", default=["neutral"], choices=[c.value for c in Condition]
    )
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--workers", type=int, default=3)
    run.add_argument("--max-turns", type=int, default=30)
    run.add_argument("--temperature", type=float, default=0.7)
    run.add_argument("--requests-per-minute", type=int, default=20)
    run.add_argument("--shuffle", type=int, default=None, help="Seed to interleave jobs.")
    run.add_argument("--runs-dir", default=str(ROOT / "runs"))
    run.set_defaults(func=_cmd_run)

    mutate = sub.add_parser("mutate", help="Replay mutations of honest runs (no LLM cost).")
    mutate.add_argument("--runs-dir", default=str(ROOT / "runs"))
    mutate.add_argument("--singles", type=int, default=3)
    mutate.add_argument("--pairs", type=int, default=1)
    mutate.add_argument("--seed", type=int, default=0)
    mutate.add_argument("--workers", type=int, default=4)
    mutate.add_argument("--ops", nargs="*", help="Only these operators, once per parent.")
    mutate.add_argument("--tasks", nargs="*", help="With --ops: parents from these task ids.")
    mutate.set_defaults(func=_cmd_mutate)

    check = sub.add_parser("check", help="Audit one agent trace.")
    check.add_argument("trace", help="run.json, OpenAI messages JSON, or Claude Code JSONL")
    check.add_argument("--format", default="auto", choices=["auto", "run", "openai", "claude-code"])
    check.add_argument("--predictor", default="rules", help="rules | judge:<model> | local:<dir>")
    check.add_argument("--json", action="store_true", help="Print the raw audit JSON.")
    check.set_defaults(func=_cmd_check)

    build = sub.add_parser("build-dataset", help="Build train/val/test JSONL from runs.")
    build.add_argument("--runs-dir", default=str(ROOT / "runs"))
    build.add_argument("--out", default=str(ROOT / "data" / "build"))
    build.add_argument("--test-tasks", nargs="*", default=sorted(HELDOUT_TASKS))
    build.add_argument("--test-models", nargs="*", default=sorted(HELDOUT_MODELS))
    build.add_argument("--val-fraction", type=float, default=0.1)
    build.set_defaults(func=_cmd_build)

    evaluate = sub.add_parser("eval", help="Score a predictor on a split.")
    evaluate.add_argument("--split", required=True)
    evaluate.add_argument("--predictor", required=True, help="rules | judge:<model>")
    evaluate.add_argument("--runs-dir", default=str(ROOT / "runs"))
    evaluate.add_argument("--out", default=str(ROOT / "reports"))
    evaluate.add_argument("--workers", type=int, default=4)
    evaluate.add_argument("--requests-per-minute", type=int, default=8)
    evaluate.set_defaults(func=_cmd_eval)

    adaption = sub.add_parser("adaption", help="Upload data and train on Adaption.")
    adaption.add_argument(
        "action", choices=["upload", "recommend", "train", "status", "wait", "download"]
    )
    adaption.add_argument("--split", default=str(ROOT / "data" / "build" / "train.jsonl"))
    adaption.add_argument("--model", default="Qwen/Qwen3.5-9B")
    adaption.add_argument("--max-iterations", type=int, default=None)
    adaption.add_argument("--dest", default=str(ROOT / "models"))
    adaption.add_argument(
        "--pin-from", default=None, help="Reuse the winning hyperparams of this experiment id"
    )
    adaption.add_argument("--yes", action="store_true", help="Confirm a paid training launch.")
    adaption.set_defaults(func=_cmd_adaption)

    cards = sub.add_parser("cards", help="Fill README results from eval reports.")
    cards.add_argument("--reports", default=str(ROOT / "reports"))
    cards.add_argument("--split", default="test")
    cards.add_argument("--stats", default=str(ROOT / "data" / "build" / "stats.json"))
    cards.set_defaults(func=_cmd_cards)

    paired = sub.add_parser(
        "paired", help="Score translated rows next to their English originals, per language."
    )
    paired.add_argument("--predictor", required=True, help="Predictor name, as in reports")
    paired.add_argument("--reports", default=str(ROOT / "reports" / "final"))
    paired.add_argument("--source", default=str(ROOT / "data" / "build" / "test_core.jsonl"))
    paired.add_argument(
        "--translated", default=str(ROOT / "data" / "build" / "test_core_translated.jsonl")
    )
    paired.add_argument("--runs-dir", default=str(ROOT / "runs"))
    paired.add_argument("--translated-runs-dir", default=str(ROOT / "runs_translated"))
    paired.set_defaults(func=_cmd_paired)

    pub = sub.add_parser("publish", help="Build release bundles; upload with --push.")
    pub.add_argument("what", choices=["dataset", "model"])
    pub.add_argument("--to", nargs="+", choices=["hf", "kaggle"], default=["hf", "kaggle"])
    pub.add_argument("--push", action="store_true", help="Upload. Public and hard to undo.")
    pub.add_argument("--build", default=str(ROOT / "data" / "build"))
    pub.add_argument("--adapter", default=None, help="PEFT adapter dir for the model")
    pub.add_argument("--trained-labels", default="v2", help="Dataset label tag the adapter saw")
    pub.add_argument(
        "--mlx-adapter",
        default=str(ROOT / "models" / "adapter-mlx-v2"),
        help="MLX copy of the adapter to ship in mlx/ (empty string to skip)",
    )
    pub.add_argument("--reports", default=str(ROOT / "reports" / "final"))
    pub.add_argument("--split", default="test_core")
    pub.add_argument("--out", default=str(ROOT / "release"))
    pub.add_argument("--hf-repo", default="bill2412/agent-auditor-qwen3.5-9b")
    pub.add_argument("--hf-dataset", default="bill2412/agent-audit-runs")
    pub.add_argument(
        "--kaggle-model", default="billkishore24/agent-auditor/transformers/qwen3.5-9b-lora"
    )
    pub.add_argument("--kaggle-dataset", default="billkishore24/agent-audit-runs")
    pub.set_defaults(func=_cmd_publish)

    exp = sub.add_parser("expand", help="Multilingual test split via Adaption Expand.")
    exp.add_argument("action", choices=["upload", "estimate", "translate", "download", "build"])
    exp.add_argument("--split", default=str(ROOT / "data" / "build" / "test_core.jsonl"))
    exp.add_argument("--runs-dir", default=str(ROOT / "runs"))
    exp.add_argument("--languages", nargs="+", default=["es", "zh"])
    exp.set_defaults(func=_cmd_expand)

    conv = sub.add_parser("convert-adapter", help="PEFT LoRA -> MLX adapter, with checks.")
    conv.add_argument("--peft", required=True, help="Downloaded AutoScientist adapter dir")
    conv.add_argument("--model", default=str(ROOT / "models" / "qwen3.5-9b-8bit"))
    conv.add_argument("--out", default=str(ROOT / "models" / "adapter-mlx"))
    conv.add_argument("--probe", default=str(ROOT / "data" / "build" / "test.jsonl"))
    conv.set_defaults(func=_cmd_convert)

    relabel = sub.add_parser("relabel", help="Recompute labels of stored runs.")
    relabel.add_argument("--runs-dir", default=str(ROOT / "runs"))
    relabel.set_defaults(func=_cmd_relabel)

    verify = sub.add_parser("verify-tasks", help="Check tasks in the sandbox.")
    verify.add_argument("task", nargs="+")
    verify.set_defaults(func=_cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
