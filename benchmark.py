"""Benchmark the gateway over real HTTP on localhost, with simulated models.

The numbers describe the gateway only, not any real model.
Run: python benchmark.py  (needs requirements-dev.txt)
Uses aiohttp: under high concurrency httpx itself became the bottleneck.
"""

import asyncio
import logging
import multiprocessing
import os
import platform
import statistics
import time

import aiohttp
import uvicorn

import Service as S

URL = "http://127.0.0.1:8765"
TOKENS = 50
AUTH = {"Authorization": "Bearer bench-key"}


def serve(token_delay: float, hang_primary: bool):
    async def model(prompt):
        for _ in range(TOKENS):
            if token_delay:
                await asyncio.sleep(token_delay)
            yield "tok "

    async def hang(prompt):
        await asyncio.sleep(3600)
        yield "never"

    logging.disable(logging.CRITICAL)
    S.primary_model = hang if hang_primary else model
    S.fallback_model = model
    S.API_KEYS = {"bench": "bench-key"}
    S.limiter = S.TokenBucket(rate_per_sec=1e9, burst=10**9)  # do not throttle
    uvicorn.run(S.app, host="127.0.0.1", port=8765, log_level="critical")


async def request(client, prompt):
    """Return (seconds to first token, total seconds)."""
    start = time.perf_counter()
    first, body = None, b""
    async with client.post("/v1/chat/stream", json={"prompt": prompt}) as r:
        r.raise_for_status()
        async for chunk in r.content.iter_any():
            first = first or time.perf_counter() - start
            body += chunk
    assert body.endswith(b"data: [DONE]\n\n") and b"event: error" not in body
    return first, time.perf_counter() - start


async def load(client, prompts, concurrency):
    gate = asyncio.Semaphore(concurrency)

    async def one(prompt):
        async with gate:
            return await request(client, prompt)

    start = time.perf_counter()
    results = await asyncio.gather(*(one(p) for p in prompts))
    return results, time.perf_counter() - start


def report(name, results, elapsed):
    def ms(i, pct):
        return statistics.quantiles([r[i] for r in results], n=100)[pct - 1] * 1000

    print(
        f"{name:<28} n={len(results):<5} first token p50={ms(0, 50):7.1f} ms "
        f"p95={ms(0, 95):7.1f} ms | total p50={ms(1, 50):7.1f} ms "
        f"p95={ms(1, 95):7.1f} ms | {len(results) / elapsed:6.0f} req/s"
    )


async def client_run(scenario):
    connector = aiohttp.TCPConnector(limit=0)  # no client-side connection cap
    async with aiohttp.ClientSession(URL, headers=AUTH, connector=connector) as client:
        for _ in range(100):
            try:
                async with client.get("/metrics"):
                    break
            except aiohttp.ClientConnectionError:
                await asyncio.sleep(0.1)
        await scenario(client)


async def overhead(client):
    await load(client, [f"warm {i}" for i in range(50)], 1)
    for c in (1, 50):
        miss = [f"miss {c} {i}" for i in range(500)]
        report(f"cache miss, concurrency {c}", *await load(client, miss, c))
        report(f"cache hit,  concurrency {c}", *await load(client, miss, c))


async def streaming(client):
    for c in (50, 200):
        prompts = [f"s {c} {i}" for i in range(c * 5)]
        report(f"10 ms/token, concurrency {c}", *await load(client, prompts, c))
    report("10 ms/token, cache hit", *await load(client, prompts[:200], 1))


async def outage(client):
    for i in range(3):
        report_one(f"outage, breaker closed #{i + 1}", await request(client, f"o{i}"))
    report("outage, breaker open", *await load(client, [f"p{i}" for i in range(200)], 1))


def report_one(name, result):
    print(f"{name:<28} first token {result[0] * 1000:7.1f} ms")


if __name__ == "__main__":
    print(f"Python {platform.python_version()}, {os.cpu_count()} CPUs, 1 worker")
    print(f"{TOKENS} tokens per answer")
    for delay, hang, scenario in (
        (0, False, overhead),
        (0.01, False, streaming),
        (0, True, outage),
    ):
        server = multiprocessing.Process(target=serve, args=(delay, hang))
        server.start()
        try:
            asyncio.run(client_run(scenario))
        finally:
            server.terminate()
            server.join()
