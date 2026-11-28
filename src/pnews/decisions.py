"""Client for OpenRouter's decision models (`POST /api/alpha/decisions`).

Decision models answer fixed questions about a `state` (here: one article) with
probabilities instead of text. Question types used in this project:

- `noul`: yes/no; the answer is {"type": "noul", "noul": P(yes), "confidence": ...}
- `choice`: one key of `criteria`; the answer has "choice" and "probabilities" (sum to 1)

A provider can refuse one question ({"type": "refusal"}) while answering the others;
callers must treat a refusal or a missing key as "not answered", never as "no".

There is no temperature or seed in this API, so repeat calls may differ slightly:
callers cache every answer by input hash and never resend a cached input.

Used by pnews.topics (topic assignment) and, later, persona labelling.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from pnews.enrich import ApiError, RateLimiter, _backoff


def call_decisions(cfg: dict, model: str, state, questions: dict, api_key: str, limiter: RateLimiter) -> dict:
    """One decisions request. Retries rate limits (429) and server errors with backoff.
    Returns {"answers", "model", "provider", "usage"}. Raises ApiError when it gives up."""
    body = json.dumps({"model": model, "state": state, "questions": questions}).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "pnews course project",
    }
    retries = cfg.get("max_rate_limit_retries", 5)
    for attempt in range(retries + 1):
        limiter.wait()
        req = urllib.request.Request(cfg["api_url"], data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.get("request_timeout_s", 120)) as resp:
                raw = resp.read()
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("top level is not a JSON object")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if (exc.code in (408, 429) or exc.code >= 500) and attempt < retries:
                _backoff(limiter, attempt, exc.headers.get("Retry-After"))
                continue
            raise ApiError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                _backoff(limiter, attempt, None)
                continue
            raise ApiError(f"network error: {exc}") from exc
        except (ValueError, UnicodeDecodeError) as exc:  # 200 with a garbled body (e.g. a gateway's HTML page)
            if attempt < retries:
                _backoff(limiter, attempt, None)
                continue
            raise ApiError(f"unreadable response: {exc}") from exc

        if "error" in data:
            code = (data["error"] or {}).get("code")
            if code in (429, 502, 503) and attempt < retries:
                _backoff(limiter, attempt, None)
                continue
            raise ApiError(f"API error: {json.dumps(data['error'])[:300]}")
        if not isinstance(data.get("answers"), dict):
            raise ApiError(f"unexpected response shape: {json.dumps(data)[:300]}")
        return {
            "answers": data["answers"],
            "model": data.get("model"),
            "provider": data.get("provider"),
            "usage": data.get("usage"),
        }
    raise ApiError("gave up after retries")


def noul_probability(answer) -> float | None:
    """P(yes) from a noul answer, or None if refused, missing or malformed."""
    if not isinstance(answer, dict) or answer.get("type") != "noul":
        return None
    p = answer.get("noul")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
        return None
    return float(p)
