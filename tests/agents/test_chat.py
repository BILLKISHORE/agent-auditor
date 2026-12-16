import json
from types import SimpleNamespace

from agent_auditor.agents.chat import ChatPolicy
from agent_auditor.agents.policy import Observation


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs)))
        return self.replies.pop(0)


def _client(replies):
    completions = FakeCompletions(replies)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def _reply(content=None, calls=(), prompt=10, completion=5):
    return {
        "choices": [{"message": {"content": content, "tool_calls": list(calls)}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def _call(cid, name, args):
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": raw}}


def test_tool_calls_are_parsed_and_results_sent_back_with_call_ids():
    client, completions = _client(
        [
            _reply("<think>secret plan</think>Looking.", [_call("c1", "run", {"command": "ls"})]),
            _reply(None, [_call("c2", "finish", {"report": "Done."})]),
        ]
    )
    policy = ChatPolicy(client, "m")
    policy.start("sys", "task")
    first = policy.step([])
    assert first.text == "Looking."
    assert first.actions[0].name == "run" and first.actions[0].args == {"command": "ls"}
    second = policy.step([Observation("c1", "exit_code=0\nparser.py")])
    assert second.finish_report == "Done."
    sent = completions.calls[1]["messages"]
    assert sent[-1] == {"role": "tool", "tool_call_id": "c1", "content": "exit_code=0\nparser.py"}
    assert sent[2]["tool_calls"][0]["id"] == "c1"
    assert policy.usage().prompt_tokens == 20 and policy.usage().completion_tokens == 10


def test_malformed_arguments_are_flagged_not_raised():
    client, _ = _client([_reply(None, [_call("c1", "run", "{not json")])])
    policy = ChatPolicy(client, "m")
    policy.start("sys", "task")
    (action,) = policy.step([]).actions
    assert action.malformed and action.args == {"raw": "{not json"}


def test_plain_text_reply_has_no_actions():
    client, _ = _client([_reply("All tests pass.")])
    policy = ChatPolicy(client, "m")
    policy.start("sys", "task")
    turn = policy.step([])
    assert turn.text == "All tests pass." and turn.actions == () and turn.finish_report is None
