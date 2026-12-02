"""A small client for Gemini's OpenAI-compatible chat API, with a disk cache of every response.

Every request and response is saved under runs/cache/, keyed by a hash of the request. Re-running a script replays
the saved response instead of calling the model, so summaries can be re-scored for free and the results are
reproducible from the repo alone.
"""

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx

from summariser.data import RUNS

BASE_URL = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
CACHE = RUNS / "cache"
RETRY_STATUS = {429, 500, 502, 503, 504}
MIN_INTERVAL_S = float(os.environ.get("LLM_MIN_INTERVAL_S", "13"))  # Gemini free tier: 5 requests/minute per model

_lock = threading.Lock()  # spaces out request starts when several threads call the model
_state = {"last_call": 0.0}


class QuotaExhaustedError(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    model: str
    usage: dict[str, Any]
    cached: bool
    key: str


def _key(payload: dict[str, Any], sample: int) -> str:
    blob = json.dumps({"payload": payload, "sample": sample}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def chat(
    messages: list[dict[str, str]],
    model: str,
    *,
    temperature: float = 0.2,
    json_mode: bool = False,
    sample: int = 0,
    max_retries: int = 6,
    offline: bool = False,
) -> Reply:
    """Send one chat request, or replay it from the cache.

    `sample` separates repeated calls with an identical request, for measuring run-to-run variation.
    `offline=True` never calls the model and raises if the response isn't cached.
    """
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    key = _key(payload, sample)
    path = CACHE / f"{key}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return Reply(saved["text"], saved["response"].get("model", model), saved["response"].get("usage", {}), True, key)
    if offline:
        raise LookupError(f"No cached response for request {key}")

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY to call the model.")

    delay = 5.0
    for attempt in range(max_retries + 1):
        with _lock:
            wait = MIN_INTERVAL_S - (time.monotonic() - _state["last_call"])
            if wait > 0:
                time.sleep(wait)
            _state["last_call"] = time.monotonic()
        started = time.monotonic()
        try:
            resp = httpx.post(
                f"{BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=180,
            )
        except httpx.TransportError as err:
            if attempt == max_retries:
                raise
            print(f"  network error ({err.__class__.__name__}), retrying in {delay:.0f}s")
            time.sleep(delay)
            delay *= 2
            continue
        if resp.status_code == 429 and "PerDay" in resp.text:
            raise QuotaExhaustedError(f"Daily free-tier quota used up for {model}. Responses so far are cached; re-run later.")
        if resp.status_code in RETRY_STATUS and attempt < max_retries:
            retry_after = resp.headers.get("retry-after")
            hint = re.search(r"retry in (\d+(?:\.\d+)?)s", resp.text)
            if retry_after and retry_after.isdigit():
                pause = float(retry_after)
            elif hint:
                pause = float(hint.group(1)) + 1
            else:
                pause = delay
            print(f"  HTTP {resp.status_code}, retrying in {pause:.0f}s")
            time.sleep(pause)
            delay = min(delay * 2, 120)
            continue
        resp.raise_for_status()
        body = resp.json()
        text = body["choices"][0]["message"].get("content") or ""
        CACHE.mkdir(parents=True, exist_ok=True)
        record = {
            "key": key,
            "sample": sample,
            "request": payload,
            "response": body,
            "text": text,
            "latency_s": round(time.monotonic() - started, 2),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return Reply(text, body.get("model", model), body.get("usage", {}), False, key)
    raise RuntimeError("unreachable")
