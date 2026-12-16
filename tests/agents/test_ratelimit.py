from types import SimpleNamespace

from agent_auditor.agents.ratelimit import RateLimitedClient, SlidingWindowLimiter


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_limiter_blocks_once_the_window_is_full_then_frees_slots():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(2, window_s=60, clock=clock, sleep=clock.sleep)
    limiter.acquire()
    limiter.acquire()
    assert clock.slept == []
    limiter.acquire()
    assert clock.slept == [60.0] and clock.now == 60.0


def test_wrapped_client_counts_every_completion_call():
    calls = []
    inner = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: calls.append(kw) or "ok")
        ),
        models="passthrough",
    )
    clock = FakeClock()
    client = RateLimitedClient(inner, SlidingWindowLimiter(1, clock=clock, sleep=clock.sleep))
    assert client.chat.completions.create(model="m") == "ok"
    client.chat.completions.create(model="m")
    assert len(calls) == 2 and clock.slept == [60.0]
    assert client.models == "passthrough"
