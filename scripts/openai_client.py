"""OpenAI-compatible requests and stream timing for the recipe probes."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path


def auth_headers() -> dict[str, str]:
    key = os.environ.get("API_KEY", "")
    path = os.environ.get("API_KEY_FILE", "")
    if not key and path:
        try:
            key = read_api_key(path)
        except (OSError, ValueError) as e:
            raise SystemExit(f"API_KEY_FILE={path}: {e}") from e
    return {"Authorization": f"Bearer {key}"} if key else {}


def read_api_key(path: str) -> str:
    p = Path(os.path.expanduser(path))
    if not p.is_file():
        raise ValueError("not a regular file")
    lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    if len(lines) != 1:
        raise ValueError(f"expected exactly one non-empty line, found {len(lines)}")
    if any(ch.isspace() for ch in lines[0]):
        raise ValueError("the key line contains whitespace")
    return lines[0]


@dataclass
class StreamResult:
    text: str
    ttft_s: float
    total_s: float
    completion_tokens: int | None
    prompt_tokens: int | None
    finish_reason: str | None
    stream_token_events: int
    raw_usage: dict = field(default_factory=dict)
    reasoning: str = ""  # reasoning_content deltas (thinking on); counted in ttft_s and stream_token_events, not in text
    stream_gaps_ms: list[float] = field(default_factory=list)

    @property
    def decode_s(self) -> float:
        return max(self.total_s - self.ttft_s, 1e-9)

    def decode_tps(self) -> float | None:
        """Prefer server usage: DSpark can send several tokens per event."""
        n = self.completion_tokens if self.completion_tokens is not None else self.stream_token_events
        if not self.stream_token_events or n <= 1:
            return None
        return (n - 1) / self.decode_s


def get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=auth_headers()), timeout=timeout) as r:
        return json.loads(r.read())


def json_request(url: str, body: dict) -> urllib.request.Request:
    return urllib.request.Request(url, data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json", **auth_headers()}, method="POST")


def post_json(url: str, body: dict, timeout: float) -> dict:
    with urllib.request.urlopen(json_request(url, body), timeout=timeout) as response:
        return json.load(response)


def greedy_logprobs(url: str, model: str, prompt: str, n: int, timeout: float, *, logprobs: bool = True):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": n, "temperature": 0, "logprobs": logprobs}
    if logprobs:
        body["top_logprobs"] = 1
    body["chat_template_kwargs"] = {"thinking": False}
    result = post_json(url + "/v1/chat/completions", body, timeout)
    choice = result["choices"][0]
    entries = (choice.get("logprobs") or {}).get("content") if logprobs else []
    return entries or [], result.get("usage", {}).get("prompt_tokens")


def flush_cache(url: str, *, attempts: int = 1, retry_s: float = 1.0) -> None:
    for attempt in range(attempts):
        req = urllib.request.Request(f"{url.rstrip('/')}/flush_cache", data=b"", headers=auth_headers())
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                response.read()
            return
        except urllib.error.HTTPError as exc:
            # SGLang returns 400 while retiring a request.
            if exc.code != 400 or attempt + 1 == attempts:
                raise
            exc.close()
            time.sleep(retry_s)


def flush_between_batches(url: str) -> None:
    flush_cache(url, attempts=10)
    time.sleep(0.5)


def sse_chunks(response: Iterable[bytes]) -> Iterator[dict]:
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        yield json.loads(payload)


def chat_stream(base_url: str, model: str, messages: list[dict], *, max_tokens: int, temperature: float = 0.0,
                seed: int | None = 0, thinking: bool = False, extra: dict | None = None, timeout: float = 3600.0) -> StreamResult:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": thinking},
    }
    if seed is not None:
        body["seed"] = seed
    if extra:
        body.update(extra)
    req = json_request(f"{base_url.rstrip('/')}/v1/chat/completions", body)
    t0 = time.perf_counter()
    ttft = None
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    last_event = None
    gaps_ms = []
    usage: dict = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for chunk in sse_chunks(resp):
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                reasoning = delta.get("reasoning_content")
                content = delta.get("content")
                if reasoning or content:
                    now = time.perf_counter()
                    if last_event is None:
                        ttft = now - t0
                    else:
                        gaps_ms.append((now - last_event) * 1000)
                    last_event = now
                if reasoning:
                    reasoning_parts.append(reasoning)
                if content:
                    text_parts.append(content)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    total = time.perf_counter() - t0
    return StreamResult(
        text="".join(text_parts),
        ttft_s=ttft if ttft is not None else total,
        total_s=total,
        completion_tokens=usage.get("completion_tokens"),
        prompt_tokens=usage.get("prompt_tokens"),
        finish_reason=finish,
        stream_token_events=len(gaps_ms) + int(last_event is not None),
        stream_gaps_ms=gaps_ms,
        raw_usage=usage,
        reasoning="".join(reasoning_parts),
    )


def is_http_error(exc: BaseException) -> bool:
    return isinstance(exc, (urllib.error.URLError, urllib.error.HTTPError, ConnectionError, TimeoutError, OSError))
