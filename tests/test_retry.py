"""The spec for retry.with_retries, as tests. A fake clock means no test really waits."""

import httpx
import pytest

from code_mode_lab.llm import APIError
from code_mode_lab.retry import with_retries

OK = {"stop_reason": "end_turn"}


def api_error(status, retry_after=None):
    headers = httpx.Headers({"retry-after": str(retry_after)} if retry_after else {})
    return APIError(status, "test_error", "boom", headers)


class FakeTime:
    """sleep() advances clock() instead of waiting, and remembers every wait."""

    def __init__(self):
        self.now, self.waits = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.waits.append(s)
        self.now += s


def scripted(*outcomes):
    """A call_model that raises or returns each outcome in turn; counts calls."""
    outcomes = list(outcomes)

    def call(request):
        call.calls += 1
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    call.calls = 0
    return call


def wrap(fake_call, t, **kw):
    return with_retries(fake_call, sleep=t.sleep, clock=t.clock, **kw)


def test_success_first_time_never_waits():
    t, fake = FakeTime(), scripted(OK)
    assert wrap(fake, t)({}) == OK
    assert fake.calls == 1 and t.waits == []


def test_retries_then_succeeds_with_growing_jittered_waits():
    t = FakeTime()
    fake = scripted(api_error(529), api_error(500), httpx.ConnectError("refused"), OK)
    assert wrap(fake, t)({}) == OK
    assert fake.calls == 4
    assert len(t.waits) == 3
    for n, w in enumerate(t.waits, start=1):
        cap = 2 ** (n - 1)
        assert 0.5 * cap <= w <= cap, f"wait {n} was {w}, expected {0.5 * cap}..{cap}"


def test_non_retryable_is_raised_at_once():
    t, bad = FakeTime(), api_error(400)
    fake = scripted(bad, OK)
    with pytest.raises(APIError) as caught:
        wrap(fake, t)({})
    assert caught.value is bad
    assert fake.calls == 1 and t.waits == []


def test_bugs_are_not_retried():
    t, fake = FakeTime(), scripted(KeyError("oops"), OK)
    with pytest.raises(KeyError):
        wrap(fake, t)({})
    assert fake.calls == 1


def test_gives_up_after_max_attempts_with_the_last_error():
    t = FakeTime()
    errors = [api_error(529) for _ in range(5)]
    fake = scripted(*errors, OK)
    with pytest.raises(APIError) as caught:
        wrap(fake, t, max_attempts=5)({})
    assert caught.value is errors[-1]
    assert fake.calls == 5 and len(t.waits) == 4


def test_retry_after_is_respected():
    t, fake = FakeTime(), scripted(api_error(429, retry_after=7), OK)
    assert wrap(fake, t)({}) == OK
    assert t.waits[0] >= 7


def test_gives_up_instead_of_sleeping_past_the_deadline():
    t = FakeTime()
    fake = scripted(api_error(429, retry_after=50), api_error(429, retry_after=50), OK)
    with pytest.raises(APIError):
        wrap(fake, t, max_total_s=60)({})
    assert fake.calls == 2
    assert t.waits == [pytest.approx(50, abs=1)]  # waited once; a second 50s would pass 60
    assert t.now <= 60


def test_time_spent_in_calls_counts_toward_the_deadline():
    t = FakeTime()

    def slow_failure(request):
        t.now += 59.6  # the request itself took 59.6s, then failed
        raise api_error(529)

    with pytest.raises(APIError):
        wrap(slow_failure, t, max_total_s=60)({})
    assert t.waits == []  # even a 0.5s wait would end past the 60s deadline


def test_each_retry_is_reported():
    t, seen = FakeTime(), []
    e1, e2 = api_error(529), api_error(429, retry_after=3)
    fake = scripted(e1, e2, OK)
    wrap(fake, t, on_retry=lambda attempt, err, wait: seen.append((attempt, err, wait)))({})
    assert [(a, e) for a, e, _ in seen] == [(1, e1), (2, e2)]
    assert [w for *_, w in seen] == t.waits
