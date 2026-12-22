"""Production-style LLM gateway: SSE streaming, rate limit, semantic cache,
timeout + circuit breaker + fallback model, and basic metrics."""

import asyncio
import time
from collections import defaultdict

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


# ---------- Model backends (swap for vLLM / an API client) ----------
async def primary_model(prompt: str):
    for word in f"Primary answer to: {prompt}".split():
        await asyncio.sleep(0.01)
        yield word + " "


async def fallback_model(prompt: str):
    for word in f"Fallback (small model) answer to: {prompt}".split():
        yield word + " "


# ---------- Rate limiter: token bucket per user ----------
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


# ---------- Semantic cache: reuse answers to near-identical questions ----------
class SemanticCache:
    def __init__(self, encode, threshold=0.95):
        self.encode, self.threshold = encode, threshold
        self.keys, self.values = [], []

    def get(self, prompt):
        if not self.keys:
            return None
        q = self.encode(prompt)
        sims = np.array(self.keys) @ q
        i = int(sims.argmax())
        return self.values[i] if sims[i] >= self.threshold else None

    def put(self, prompt, answer):
        self.keys.append(self.encode(prompt))
        self.values.append(answer)


def toy_encode(text, dim=256):  # replace with a real embedding model
    v = np.zeros(dim)
    t = f" {text.lower().strip(' ?!.')} "
    for j in range(len(t) - 2):
        v[sum(map(ord, t[j : j + 3])) * 31 % dim] += 1
    return v / max(np.linalg.norm(v), 1e-9)


# ---------- Circuit breaker ----------
class CircuitBreaker:
    def __init__(self, max_failures=3, reset_after=30.0):
        self.max_failures, self.reset_after = max_failures, reset_after
        self.failures, self.opened_at = 0, None

    def is_open(self):
        if self.opened_at and time.monotonic() - self.opened_at > self.reset_after:
            self.failures, self.opened_at = 0, None  # half-open: try primary again
        return self.opened_at is not None

    def record(self, ok: bool):
        if ok:
            self.failures = 0
        else:
            self.failures += 1
            if self.failures >= self.max_failures:
                self.opened_at = time.monotonic()


# ---------- App ----------
app = FastAPI()
limiter = TokenBucket(rate_per_sec=1, burst=5)
cache = SemanticCache(toy_encode)
breaker = CircuitBreaker()
metrics = defaultdict(int)
FIRST_TOKEN_TIMEOUT = 2.0


class ChatRequest(BaseModel):
    user_id: str
    prompt: str


async def stream_answer(prompt: str):
    cached = cache.get(prompt)
    if cached:
        metrics["cache_hits"] += 1
        yield f"data: {cached}\n\n"
        yield "data: [DONE]\n\n"
        return
    use_primary = not breaker.is_open()
    gen = (primary_model if use_primary else fallback_model)(prompt)
    parts = []
    try:
        first = await asyncio.wait_for(gen.__anext__(), FIRST_TOKEN_TIMEOUT)
        if use_primary:
            breaker.record(True)
    except Exception:  # timeout or backend error
        if use_primary:
            breaker.record(False)
        metrics["fallbacks"] += 1
        gen = fallback_model(prompt)
        first = await gen.__anext__()
    parts.append(first)
    yield f"data: {first}\n\n"
    async for tok in gen:
        parts.append(tok)
        yield f"data: {tok}\n\n"
    cache.put(prompt, "".join(parts).strip())
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/stream")
async def chat(req: ChatRequest):
    metrics["requests"] += 1
    if not limiter.allow(req.user_id):
        metrics["rate_limited"] += 1
        raise HTTPException(status_code=429, detail="Too many requests")
    if len(req.prompt) > 4000:
        raise HTTPException(status_code=400, detail="Prompt too long")
    return StreamingResponse(stream_answer(req.prompt), media_type="text/event-stream")


@app.get("/metrics")
def get_metrics():
    return dict(metrics)


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    c = TestClient(app)
    body = c.post(
        "/v1/chat/stream", json={"user_id": "u1", "prompt": "What is RAG?"}
    ).text
    print(body.replace("\n\n", " | ")[:120])
    print(
        c.post(
            "/v1/chat/stream", json={"user_id": "u1", "prompt": "what is rag"}
        ).text[:60]
    )
    codes = [
        c.post("/v1/chat/stream", json={"user_id": "u2", "prompt": f"q{i}"}).status_code
        for i in range(7)
    ]
    print("u2 status codes:", codes)

    async def broken(prompt):  # simulate a primary outage
        await asyncio.sleep(5)
        yield "never"

    globals()["primary_model"] = broken
    for i in range(4):
        r = c.post(
            "/v1/chat/stream", json={"user_id": f"x{i}", "prompt": f"outage test {i}"}
        )
        print(
            "outage",
            i,
            r.text[:40].replace("\n", " "),
            "| breaker open:",
            breaker.is_open(),
        )
    print("metrics:", c.get("/metrics").json())
