import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import Service as S


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(S, "cache", S.ResponseCache())
    monkeypatch.setattr(S, "breaker", S.CircuitBreaker())
    monkeypatch.setattr(S, "limiter", S.TokenBucket(rate_per_sec=1, burst=5))
    monkeypatch.setattr(S, "API_KEYS", {"alice": "key-a", "bob": "key-b"})
    monkeypatch.setattr(S, "FIRST_TOKEN_TIMEOUT", 0.1)
    monkeypatch.setattr(S, "TOKEN_TIMEOUT", 0.1)
    monkeypatch.setattr(S, "TOTAL_TIMEOUT", 0.5)
    S.metrics.clear()


def model(*tokens, error=False, stall=False):
    async def gen(prompt):
        for token in tokens:
            yield token
        if error:
            raise RuntimeError("secret internal detail")
        if stall:
            await asyncio.sleep(60)

    return gen


def run(prompt="hi", user="alice"):
    async def collect():
        return "".join([x async for x in S.stream_answer(user, prompt)])

    return asyncio.run(collect())


def post(body, key=None):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return TestClient(S.app).post("/v1/chat/stream", json=body, headers=headers)


def test_requires_valid_api_key():
    assert post({"prompt": "hi"}).status_code == 401
    assert post({"prompt": "hi"}, "wrong").status_code == 401
    assert post({"prompt": "hi"}, "key-a").status_code == 200


def test_no_configured_keys_rejects_everyone(monkeypatch):
    monkeypatch.setattr(S, "API_KEYS", S.load_api_keys(""))
    assert post({"prompt": "hi"}, "key-a").status_code == 401


def test_rate_limit_ignores_user_id_in_body():
    codes = [
        post({"prompt": f"q{i}", "user_id": f"u{i}"}, "key-a").status_code
        for i in range(7)
    ]
    assert codes == [200] * 5 + [429] * 2


def test_cache_is_per_user_and_exact():
    run("report for 2024")
    assert S.cache.get("alice", "report for 2024")
    assert S.cache.get("bob", "report for 2024") is None
    assert S.cache.get("alice", "report for 2025") is None


def test_cache_size_and_age_limits():
    small = S.ResponseCache(max_entries=2)
    for p in "abc":
        small.put("u", p, p)
    assert [small.get("u", p) for p in "abc"] == [None, "b", "c"]
    expired = S.ResponseCache(ttl=0)
    expired.put("u", "a", "a")
    assert expired.get("u", "a") is None


@pytest.mark.parametrize("failure", [{"error": True}, {"stall": True}])
def test_failure_after_first_token(monkeypatch, failure):
    monkeypatch.setattr(S, "primary_model", model("partial ", **failure))
    out = run()
    assert "event: error" in out and out.endswith("data: [DONE]\n\n")
    assert "secret" not in out and "Fallback" not in out
    assert S.breaker.failures == 1
    assert S.cache.get("alice", "hi") is None


def test_total_timeout(monkeypatch):
    async def endless(prompt):
        while True:
            await asyncio.sleep(0.05)
            yield "x"

    monkeypatch.setattr(S, "primary_model", endless)
    assert "event: error" in run()


@pytest.mark.parametrize("primary", [model(error=True), model(stall=True), model()])
def test_fallback_is_used_and_not_cached(monkeypatch, primary):
    monkeypatch.setattr(S, "primary_model", primary)
    assert "Fallback" in run()
    assert S.cache.get("alice", "hi") is None


@pytest.mark.parametrize("fallback", [model(error=True), model(stall=True)])
def test_both_models_fail(monkeypatch, fallback):
    monkeypatch.setattr(S, "primary_model", model(error=True))
    monkeypatch.setattr(S, "fallback_model", fallback)
    out = run()
    assert "event: error" in out and out.endswith("data: [DONE]\n\n")


def test_newlines_keep_sse_framing(monkeypatch):
    monkeypatch.setattr(S, "primary_model", model("line1\n\nline2"))
    for out in (run(), run()):  # live, then cached
        first, done, tail = out.split("\n\n")
        assert json.loads(first.removeprefix("data: "))["token"] == "line1\n\nline2"
        assert (done, tail) == ("data: [DONE]", "")


def test_half_open_allows_one_trial():
    breaker = S.CircuitBreaker(max_failures=1, reset_after=0)
    old = breaker.acquire()
    breaker.record(breaker.acquire(), False)
    breaker.record(old, True)  # late success must not close it
    assert breaker.is_open()
    trial = breaker.acquire()
    assert trial == "trial" and breaker.acquire() is None
    breaker.record(trial, False)
    assert breaker.is_open()
    breaker.record(breaker.acquire(), True)
    assert not breaker.is_open()


def test_abandoned_trial_is_released(monkeypatch):
    monkeypatch.setattr(S, "breaker", S.CircuitBreaker(max_failures=1, reset_after=0))
    S.breaker.record("closed", False)

    async def disconnect():
        stream = S.stream_answer("alice", "hi")
        await stream.__anext__()
        await stream.aclose()

    asyncio.run(disconnect())
    assert S.breaker.acquire() == "trial"
