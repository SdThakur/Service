# LLM Gateway

A small FastAPI gateway that sits in front of a language model and shows the usual production safeguards in one file, [`Service.py`](Service.py).

It is a **demo**: the models are stand-ins and all state is held in memory.

## Features

- **API-key authentication** with bearer tokens
- **Streaming** responses over Server-Sent Events (SSE)
- **Rate limiting** with a token bucket per user (1 request/s, burst of 5)
- **Response cache** per user, for identical prompts only (1000 entries, 5-minute expiry)
- **Timeouts** of 2 s for the first token, 5 s between tokens and 60 s per model attempt
- **Fallback model** when the primary fails before sending anything
- **Circuit breaker** that skips the primary for 30 s after 3 consecutive failures, then tries one request
- **Counters** for requests, cache hits, rate limiting, fallbacks and model errors

## Request flow

1. Reject the request without a valid API key (401), over the rate limit (429) or with a prompt longer than 4000 characters (400).
2. Return the cached answer if this user sent the same prompt recently.
3. Otherwise call the primary model, or the fallback model if the breaker is open.
4. If the primary fails before its first token, switch to the fallback. If it fails later, send an error event.
5. Cache the answer if the primary completed it.

## Setup

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
```

## Run

Set the API keys as `user:key` pairs separated by commas. With none set, every chat request is rejected.

```bash
export GATEWAY_API_KEYS="alice:$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

```bash
uvicorn Service:app --port 8000
```

## Demo and tests

Both need the development requirements.

```bash
pip install -r requirements-dev.txt
```

The demo needs no server or keys, and shows the cache, rate limiter and a simulated primary outage:

```bash
python Service.py
```

```bash
pytest
```

## Benchmark

```bash
python benchmark.py
```

Measured over localhost with one worker on 4 CPUs, Python 3.13 and simulated models (50 tokens per answer), across three runs. The load generator ran on the same machine. These figures describe the gateway only, not a real model.

| Scenario | Result |
|----------|--------|
| One request at a time, instant model | 1.5–1.9 ms median total time |
| 200 concurrent streams, 10 ms per token | 1000 of 1000 completed, p95 time to first token 127–162 ms |
| Primary model hanging, breaker closed | First token after about 2.0 s |
| Primary model hanging, breaker open | First token after about 1 ms (median) |

## API

### `POST /v1/chat/stream`

Run this in a shell where `GATEWAY_API_KEYS` is set to a single pair:

```bash
curl -N http://localhost:8000/v1/chat/stream \
  -H "Authorization: Bearer ${GATEWAY_API_KEYS#*:}" \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "What is RAG?"}'
```

Each event carries JSON, and the stream ends with `data: [DONE]`:

```
data: {"token": "Primary "}

data: {"token": "answer "}

data: [DONE]
```

A cached answer arrives as a single token event. If the answer cannot be completed, an error event comes before `[DONE]`, and any tokens already received are incomplete:

```
event: error
data: {"error": "The model could not complete the answer"}
```

| Status | Meaning |
|--------|---------|
| 200 | Stream started |
| 400 | Prompt longer than 4000 characters |
| 401 | Missing or invalid API key |
| 422 | Missing or invalid fields |
| 429 | Rate limit exceeded |

### `GET /metrics`

Returns the counters as JSON. A counter appears once it has been incremented.

## Using real models

Replace `primary_model` and `fallback_model` with async generators that yield tokens, for example from vLLM or a hosted API. They must not block the event loop, or the timeouts cannot fire.

## Limitations

- Each worker process has its own cache, rate limits, breaker and counters. Use a shared store to run several.
- API keys come from an environment variable, so changing them needs a restart.
- `/metrics` has no authentication. Do not expose it publicly.
- Serve the gateway over HTTPS so keys are not sent in clear text.
