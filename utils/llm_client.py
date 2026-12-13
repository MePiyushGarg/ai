"""Gemini primary, Groq fallback, exponential backoff, Pydantic-validated JSON."""
from __future__ import annotations

import json
import os
import random
import time
from typing import Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from utils.common import cfg, log

T = TypeVar("T", bound=BaseModel)
LOG = log("llm")
RETRYABLE = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


def post_with_backoff(url: str, **kw) -> requests.Response:
    """POST with exponential backoff on network errors and retryable status codes."""
    conf = cfg("settings")["retries"]
    last = ""
    for attempt in range(conf["http_attempts"]):
        try:
            resp = requests.post(url, timeout=kw.pop("timeout", 120), **kw)
            if resp.status_code < 400:
                return resp
            last = f"HTTP {resp.status_code}: {resp.text[:400]}"
            if resp.status_code not in RETRYABLE:
                break
        except requests.RequestException as exc:
            last = str(exc)
        if attempt < conf["http_attempts"] - 1:
            time.sleep(conf["backoff_base_s"] ** (attempt + 1) + random.random())
    raise LLMError(last)


def _gemini(model: str, system: str, prompt: str, temperature: float) -> str:
    resp = post_with_backoff(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
        },
    )
    try:
        return "".join(p.get("text", "") for p in resp.json()["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError) as exc:
        raise LLMError(f"unexpected Gemini response: {resp.text[:400]}") from exc


def _groq(model: str, system: str, prompt: str, temperature: float) -> str:
    resp = post_with_backoff(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        json={
            "model": model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        },
    )
    return resp.json()["choices"][0]["message"]["content"]


def _providers():
    models = cfg("settings")["models"]
    if os.getenv("GEMINI_API_KEY"):
        override = os.getenv("GEMINI_MODEL")
        for m in ([override] if override else models["gemini"]):
            yield f"gemini:{m}", lambda s, p, t, m=m: _gemini(m, s, p, t)
    if os.getenv("GROQ_API_KEY"):
        m = os.getenv("GROQ_MODEL") or models["groq"]
        yield f"groq:{m}", lambda s, p, t, m=m: _groq(m, s, p, t)


def generate_json(system: str, prompt: str, schema: Type[T], temperature: float = 0.8, attempts: int = 3) -> T:
    """Return a validated `schema` instance. Validation errors are fed back and retried."""
    providers = list(_providers())
    if not providers:
        raise LLMError("set GEMINI_API_KEY (or GROQ_API_KEY)")
    full = f"{prompt}\n\nReturn ONLY one JSON object matching this JSON Schema:\n{json.dumps(schema.model_json_schema())}"
    errors: list[str] = []
    for name, call in providers:
        request = full
        for _ in range(attempts):
            try:
                raw = call(system, request, temperature).strip()
                raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```")
                return schema.model_validate_json(raw)
            except ValidationError as exc:
                errors.append(f"{name}: {exc}")
                request = f"{full}\n\nYour previous answer failed validation. Fix every error:\n{str(exc)[:2000]}"
            except (LLMError, requests.RequestException, KeyError, ValueError) as exc:
                errors.append(f"{name}: {exc}")
                break
        LOG.warning("provider %s gave no valid result: %s", name, errors[-1][:300])
    raise LLMError("all LLM providers failed:\n" + "\n".join(errors[-4:]))
