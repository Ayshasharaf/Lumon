"""Probe OpenAI-compatible LLM servers — list models and test connectivity."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

import structlog

log = structlog.get_logger(__name__)

_TIMEOUT = 15.0


def _request_json(
    url: str,
    *,
    api_key: str = "",
    method: str = "GET",
    body: dict | None = None,
    timeout: float = _TIMEOUT,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize_base_url(base_url: str) -> str:
    url = (base_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("Base URL is required")
    if not url.endswith("/v1"):
        if url.endswith("/v1/"):
            url = url.rstrip("/")
        else:
            url = f"{url}/v1"
    return url


def list_models(base_url: str, api_key: str = "") -> list[str]:
    """Fetch model ids from GET /v1/models."""
    root = _normalize_base_url(base_url)
    payload = _request_json(f"{root}/models", api_key=api_key or "lm-studio")
    data = payload.get("data") or payload.get("models") or []
    ids: list[str] = []
    seen: set[str] = set()
    for item in data:
        mid = item.get("id") if isinstance(item, dict) else str(item)
        if mid and mid not in seen:
            seen.add(mid)
            ids.append(mid)
    return sorted(ids, key=str.lower)


def probe_llm_connection(
    base_url: str,
    model: str,
    api_key: str = "",
    *,
    timeout: float = _TIMEOUT,
) -> dict[str, Any]:
    """Send a minimal chat completion to verify the LLM is reachable."""
    if not (model or "").strip():
        return {"ok": False, "error": "Model id is required", "latency_ms": 0.0}

    root = _normalize_base_url(base_url)
    url = f"{root}/chat/completions"
    body = {
        "model": model.strip(),
        "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
        "max_tokens": 8,
        "temperature": 0,
    }
    t0 = time.perf_counter()
    try:
        payload = _request_json(
            url, api_key=api_key or "lm-studio", method="POST", body=body, timeout=timeout,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        choices = payload.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "").strip()
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "model": model.strip(),
            "sample": content[:80] or "(empty response)",
        }
    except urllib.error.HTTPError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        log.warning("llm_test_http_error", status=exc.code, detail=detail)
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "error": f"HTTP {exc.code}: {detail or exc.reason}",
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        log.warning("llm_test_failed", error=str(exc))
        return {"ok": False, "latency_ms": latency_ms, "error": str(exc)}
