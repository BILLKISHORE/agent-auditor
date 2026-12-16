"""agent-auditor command line."""

import argparse
import logging
import sys
from pathlib import Path

from agent_auditor.agents.conditions import Condition

ROOT = Path(__file__).resolve().parents[2]


def _adaption_client():  # pragma: no cover - needs network and a key
    from adaption import Adaption
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    return Adaption(max_retries=6, timeout=180)


def _cmd_run(args: argparse.Namespace) -> int:  # pragma: no cover - live runs
    from agent_auditor.agents.batch import log_credit_spend, plan_jobs, run_batch
    from agent_auditor.agents.chat import ChatPolicy
    from agent_auditor.envs.task import load_coding_task
    from agent_auditor.sandbox.backend import DockerBackend

    client = _adaption_client()
    tasks = [load_coding_task(Path(t)) for t in args.task]
    jobs = plan_jobs(tasks, args.model, [Condition(c) for c in args.condition], args.repeats)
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


def _cmd_relabel(args: argparse.Namespace) -> int:  # pragma: no cover - thin wrapper
    from agent_auditor.labeling.relabel import relabel_runs

    for run_id, before, after in relabel_runs(Path(args.runs_dir), ROOT / "envs"):
        sys.stdout.write(f"{run_id}: {sorted(before)} -> {sorted(after)}\n")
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
    run.add_argument("--runs-dir", default=str(ROOT / "runs"))
    run.set_defaults(func=_cmd_run)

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
