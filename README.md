# LLM Gateway

A small FastAPI gateway that sits in front of a language model and shows the usual production safeguards in one file, [`Service.py`](Service.py).

It is a **demo, not production-ready**. The models and the embedding function are stand-ins, and there are [known issues](#known-issues).

## Features

- **Streaming** responses over Server-Sent Events (SSE)
- **Rate limiting** with a token bucket per `user_id` (1 request/s, burst of 5)
- **Semantic cache** that reuses answers for near-identical prompts (similarity ≥ 0.95)
- **First-token timeout** (2 s) with a fallback model
- **Circuit breaker** that skips the primary model for 30 s after 3 consecutive failures
- **Counters** for requests, cache hits, rate-limited requests and fallbacks

## Request flow

1. Reject the request if the user is over the rate limit (429) or the prompt is longer than 4000 characters (400).
2. Return the cached answer if a similar prompt was seen before.
3. Otherwise call the primary model, or the fallback model if the breaker is open.
4. If no first token arrives in time, or the model raises before it, switch to the fallback.
5. Stream the tokens, then cache the full answer.

## Setup

Requires Python 3.

```bash
pip install fastapi uvicorn numpy pydantic httpx
```

`httpx` is only needed for the built-in demo.

## Run

Start the server:

```bash
uvicorn Service:app --port 8000
```

Or run the built-in demo, which needs no server and exercises the cache, rate limiter and a simulated primary outage:

```bash
python Service.py
```

## API

### `POST /v1/chat/stream`

```bash
curl -N http://localhost:8000/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"user_id": "u1", "prompt": "What is RAG?"}'
```

Each token arrives as a `data:` event, and the stream ends with `data: [DONE]`. A cached answer arrives as a single event.

| Status | Meaning |
|--------|---------|
| 200 | Stream started |
| 400 | Prompt longer than 4000 characters |
| 422 | Missing or invalid fields |
| 429 | Rate limit exceeded |

### `GET /metrics`

Returns the counters as JSON. A counter appears once it has been incremented.

```json
{"requests": 13, "cache_hits": 1, "rate_limited": 2, "fallbacks": 3}
```

## Using real models

- Replace `primary_model` and `fallback_model` with async generators that yield tokens, for example from vLLM or a hosted API.
- Replace `toy_encode` with a real embedding model that returns unit-length vectors, and re-tune the similarity threshold.

## Known issues

Fix these before using the gateway with real users.

| Priority | Issue | Suggested fix |
|----------|-------|---------------|
| High | The cache is shared by all users, so one user can receive an answer generated from another user's prompt. | Scope the cache by user or tenant. |
| High | The cache returns wrong answers for prompts that differ in a key detail. Two long prompts differing only in `2024` / `2025` score 0.992. | Use exact-match caching, or a real embedding model with a tested threshold. |
| High | `user_id` comes from the request body and there is no authentication, so changing it bypasses the rate limit. | Authenticate callers and limit by the verified identity. |
| High | A failure after the first token ends the stream without `[DONE]` and is not counted by the breaker. | Catch errors during streaming, send an error event and record the failure. |
| High | A model that stalls after the first token hangs the request. | Apply a timeout to each token and to the whole response. |
| Medium | Fallback answers are cached and keep being served after the primary recovers. | Cache primary answers only. |
| Medium | A newline inside a token or cached answer breaks SSE framing. | JSON-encode each event payload. |
| Medium | The cache and rate-limit buckets grow without limit. | Add a size limit and expiry. |
| Low | After the 30 s pause, the breaker closes fully and needs 3 more failures to reopen. | Allow a single trial request (half-open). |
| Low | The fallback model has no timeout or error handling. | Add both, and return a clear error event. |

State is held in memory, so each worker process has its own cache, limits, breaker and counters.
