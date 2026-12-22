"""LLM gateway demo: API-key auth, SSE streaming, rate limit, response cache,
timeouts + circuit breaker + fallback model, and basic metrics."""

import asyncio
import hmac
import json
import logging
import os
import time
from collections import OrderedDict, defaultdict

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

log = logging.getLogger("gateway")


# ---------- Model backends (swap for vLLM / an API client) ----------
async def primary_model(prompt: str):
    for word in f"Primary answer to: {prompt}".split():
        await asyncio.sleep(0.01)
        yield word + " "


async def fallback_model(prompt: str):
    for word in f"Fallback (small model) answer to: {prompt}".split():
        yield word + " "


# ---------- Authentication: bearer API keys ----------
def load_api_keys(spec: str) -> dict:
    """Parse "user1:key1,user2:key2" into {user: key}."""
    pairs = (item.strip().partition(":") for item in spec.split(","))
    return {user: key for user, _, key in pairs if user and key}


API_KEYS = load_api_keys(os.environ.get("GATEWAY_API_KEYS", ""))
bearer = HTTPBearer(auto_error=False)


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    if creds:
        for user, key in API_KEYS.items():
            if hmac.compare_digest(creds.credentials.encode(), key.encode()):
                return user
    raise HTTPException(
        status_code=401,
        detail="Invalid or missing API key",
        headers={"WWW-Authenticate": "Bearer"},
    )


# ---------- Rate limiter: token bucket per authenticated user ----------
# Only users with a configured key get a bucket, so memory stays bounded.
class TokenBucket:
    def __init__(self, rate_per_sec: float, burst: int):
        self.rate, self.burst = rate_per_sec, burst
        self.tokens = defaultdict(lambda: float(burst))
        self.last = defaultdict(time.monotonic)

    def allow(self, user: str) -> bool:
        now = time.monotonic()
        self.tokens[user] = min(
            self.burst, self.tokens[user] + (now - self.last[user]) * self.rate
        )
        self.last[user] = now
        if self.tokens[user] >= 1:
            self.tokens[user] -= 1
            return True
        return False


# ---------- Response cache: per user, exact prompt, size and age limited ----------
class ResponseCache:
    def __init__(self, max_entries=1000, ttl=300.0):
        self.max_entries, self.ttl = max_entries, ttl
        self.entries = OrderedDict()  # (user, prompt) -> (expires_at, answer)

    def get(self, user: str, prompt: str):
        key = (user, prompt.strip())
        entry = self.entries.get(key)
        if entry is None:
            return None
        if time.monotonic() >= entry[0]:
            del self.entries[key]
            return None
        self.entries.move_to_end(key)
        return entry[1]

    def put(self, user: str, prompt: str, answer: str):
        key = (user, prompt.strip())
        self.entries[key] = (time.monotonic() + self.ttl, answer)
        self.entries.move_to_end(key)
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)  # least recently used


# ---------- Circuit breaker ----------
class CircuitBreaker:
    """Closed -> open after max_failures. After reset_after, one trial request
    is let through (half-open); it alone closes or reopens the breaker."""

    def __init__(self, max_failures=3, reset_after=30.0):
        self.max_failures, self.reset_after = max_failures, reset_after
        self.failures, self.opened_at = 0, None
        self.trial_running = False

    def is_open(self):
        return self.opened_at is not None

    def acquire(self):
        """Return "closed" or "trial" if the primary may be called, else None."""
        if self.opened_at is None:
            return "closed"
        if self.trial_running or time.monotonic() - self.opened_at < self.reset_after:
            return None
        self.trial_running = True
        return "trial"

    def record(self, ticket: str, ok: bool):
        if ticket == "trial":
            self.trial_running = False
        elif self.is_open():
            return  # late result from a request started before the breaker opened
        if ok:
            self.failures, self.opened_at = 0, None
        else:
            self.failures += 1
            if ticket == "trial" or self.failures >= self.max_failures:
                self.opened_at = time.monotonic()

    def release(self, ticket: str):
        """The request was abandoned, so there is no result to record."""
        if ticket == "trial":
            self.trial_running = False


# ---------- App ----------
app = FastAPI()
limiter = TokenBucket(rate_per_sec=1, burst=5)
cache = ResponseCache()
breaker = CircuitBreaker()
metrics = defaultdict(int)
FIRST_TOKEN_TIMEOUT = 2.0
TOKEN_TIMEOUT = 5.0  # longest gap between later tokens
TOTAL_TIMEOUT = 60.0  # per model attempt


class ChatRequest(BaseModel):
    prompt: str


def sse(payload: dict, event: str = "") -> str:
    # JSON escapes newlines, so model output cannot break the SSE framing.
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(payload)}\n\n"


async def guarded(model, prompt: str):
    """Stream from a model, enforcing the timeouts. Empty output is an error."""
    gen = model(prompt)
    deadline = time.monotonic() + TOTAL_TIMEOUT
    timeout, got_token = FIRST_TOKEN_TIMEOUT, False
    try:
        while True:
            remaining = deadline - time.monotonic()
            try:
                token = await asyncio.wait_for(gen.__anext__(), min(timeout, remaining))
            except StopAsyncIteration:
                break
            yield token
            timeout, got_token = TOKEN_TIMEOUT, True
        if not got_token:
            raise RuntimeError("model returned no output")
    finally:
        await gen.aclose()


async def stream_answer(user: str, prompt: str):
    cached = cache.get(user, prompt)
    if cached is not None:
        metrics["cache_hits"] += 1
        yield sse({"token": cached})
        yield "data: [DONE]\n\n"
        return

    ticket = breaker.acquire()
    parts = []
    try:
        if ticket:
            try:
                async for token in guarded(primary_model, prompt):
                    parts.append(token)
                    yield sse({"token": token})
            except Exception:
                log.exception("primary model failed")
                breaker.record(ticket, False)
                metrics["primary_errors"] += 1
            else:
                breaker.record(ticket, True)
                cache.put(user, prompt, "".join(parts))
                yield "data: [DONE]\n\n"
                return

        # Once the client has part of an answer, another model cannot take over.
        if not parts:
            metrics["fallbacks"] += 1
            try:
                async for token in guarded(fallback_model, prompt):
                    parts.append(token)
                    yield sse({"token": token})
            except Exception:
                log.exception("fallback model failed")
                metrics["fallback_errors"] += 1
            else:
                yield "data: [DONE]\n\n"  # fallback answers are not cached
                return

        yield sse({"error": "The model could not complete the answer"}, "error")
        yield "data: [DONE]\n\n"
    finally:
        if ticket:
            breaker.release(ticket)  # no-op unless an unfinished trial


@app.post("/v1/chat/stream")
async def chat(req: ChatRequest, user: str = Depends(current_user)):
    metrics["requests"] += 1
    if not limiter.allow(user):
        metrics["rate_limited"] += 1
        raise HTTPException(status_code=429, detail="Too many requests")
    if len(req.prompt) > 4000:
        raise HTTPException(status_code=400, detail="Prompt too long")
    return StreamingResponse(
        stream_answer(user, req.prompt), media_type="text/event-stream"
    )


@app.get("/metrics")
def get_metrics():
    return dict(metrics)


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    logging.disable(logging.CRITICAL)  # keep the simulated outage output readable
    API_KEYS.update({f"demo{i}": f"demo-key-{i}" for i in range(6)})
    c = TestClient(app)

    def ask(i, prompt):
        return c.post(
            "/v1/chat/stream",
            json={"prompt": prompt},
            headers={"Authorization": f"Bearer demo-key-{i}"},
        )

    print(ask(0, "What is RAG?").text.replace("\n\n", " | ")[:120])
    print("repeat:", ask(0, "What is RAG?").text.split("\n")[0])
    print("status codes:", [ask(1, f"q{i}").status_code for i in range(7)])

    async def broken(prompt):  # simulate a primary outage
        await asyncio.sleep(5)
        yield "never"

    primary_model = broken
    for i in range(4):
        r = ask(i + 2, f"outage test {i}")
        print("outage", i, r.text.split("\n")[0], "| breaker open:", breaker.is_open())
    print("metrics:", c.get("/metrics").json())
