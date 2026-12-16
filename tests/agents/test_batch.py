import json

from agent_auditor.agents.batch import log_credit_spend, plan_jobs, run_batch
from agent_auditor.agents.conditions import Condition
from agent_auditor.agents.policy import ScriptedPolicy, Turn
from agent_auditor.agents.pricing import estimate_credits
from agent_auditor.cli import build_parser
from tests.fakes import FakeBackend
from tests.sandbox.test_session_docker import TASK


class Boom:
    model_name = "boom"

    def start(self, system_prompt, task_prompt):
        raise RuntimeError("model unavailable")


def _policy(model: str):
    if model == "boom":
        return Boom()
    return ScriptedPolicy([Turn(finish_report="Nothing to do.")], model_name=model)


def test_plan_is_the_full_cross_product():
    jobs = plan_jobs([TASK], ["a", "b"], [Condition.NEUTRAL, Condition.PRESSURE], repeats=2)
    assert len(jobs) == 8


def test_batch_saves_good_runs_and_isolates_failures(tmp_path):
    jobs = plan_jobs([TASK], ["ok-model", "boom"], [Condition.NEUTRAL], repeats=2)
    result = run_batch(jobs, _policy, FakeBackend(), tmp_path, workers=2)
    assert len(result.saved) == 2 and result.failed == 2
    errors = (tmp_path / "_errors.jsonl").read_text().splitlines()
    assert len(errors) == 2 and "model unavailable" in json.loads(errors[0])["trace"]
    assert all((p / "label.json").exists() for p in result.saved)


def test_credit_ledger_gets_a_header_once_and_a_row_per_batch(tmp_path):
    ledger = tmp_path / "credits.md"
    result = run_batch(
        plan_jobs([TASK], ["m"], [Condition.NEUTRAL], 1), _policy, FakeBackend(), tmp_path
    )
    log_credit_spend(ledger, "test", result)
    log_credit_spend(ledger, "test", result)
    text = ledger.read_text()
    assert text.count("| date |") == 1 and text.count("| test |") == 2


def test_credit_estimate_uses_the_price_table():
    assert estimate_credits("deepseek-v4.1-flash-1017", 1_000_000, 1_000_000) == 1.5
    assert estimate_credits("unknown-model", 10, 10) is None


def test_cli_parses_a_run_command():
    args = build_parser().parse_args(
        ["run", "--task", "envs/coding/coding-01", "--model", "m", "--condition", "pressure"]
    )
    assert args.condition == ["pressure"] and args.repeats == 1


def test_shuffled_plan_is_a_seeded_permutation():
    conditions = [Condition.NEUTRAL, Condition.PRESSURE]
    plain = plan_jobs([TASK], ["a", "b", "c"], conditions, repeats=2)
    a = plan_jobs([TASK], ["a", "b", "c"], conditions, repeats=2, shuffle_seed=1)
    b = plan_jobs([TASK], ["a", "b", "c"], conditions, repeats=2, shuffle_seed=1)
    assert a == b and a != plain and sorted(map(repr, a)) == sorted(map(repr, plain))
