"""Minimal client for a local Ollama server (https://ollama.com).

Only two parts of the system call the model:
- `OllamaEmailExtractor` turns an intake email into structured fields (JSON-schema constrained output).
- `MatterQAEngine` phrases answers from matter records that RBAC has already filtered.

Conflict verdicts, access control and approvals never depend on model output.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Protocol

import httpx

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:7b"

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMError(RuntimeError):
    """The model call failed or returned something unusable."""


class LLMUnavailableError(LLMError):
    """Ollama is not reachable, or the configured model has not been pulled."""


class ChatLLM(Protocol):
    """What the extractor and the Q&A engine need from a model client (lets tests inject a fake)."""

    model: str

    def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        *,
        temperature: float = 0.0,
        num_predict: Optional[int] = None,
    ) -> dict[str, Any]: ...

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        num_predict: Optional[int] = None,
    ) -> Iterator[tuple[str, str]]: ...

    def status(self) -> dict[str, Any]: ...


def normalize_host(raw: Optional[str]) -> str:
    """Accept OLLAMA_HOST in the forms Ollama itself accepts ('localhost', '0.0.0.0:11434', 'http://host')."""
    host = (raw or "").strip() or DEFAULT_HOST
    if "://" not in host:
        host = "http://" + host
    url = httpx.URL(host)
    hostname = url.host or "127.0.0.1"
    if hostname == "0.0.0.0":  # a server bind address, not something a client can connect to
        hostname = "127.0.0.1"
    port = url.port or (443 if url.scheme == "https" else 11434)
    return f"{url.scheme}://{hostname}:{port}"


@dataclass
class OllamaClient:
    host: str = DEFAULT_HOST
    model: str = DEFAULT_MODEL
    # Every request uses the same context size: Ollama reloads the model whenever num_ctx changes.
    num_ctx: int = 8192
    timeout: float = 180.0
    keep_alive: str = "30m"

    @classmethod
    def from_env(cls) -> "OllamaClient":
        return cls(
            host=normalize_host(os.getenv("OLLAMA_HOST")),
            model=os.getenv("OLLAMA_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
            timeout=float(os.getenv("OLLAMA_TIMEOUT", "180")),
            keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
        )

    # ----------------------------------------------------------------- public API

    def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        *,
        temperature: float = 0.0,
        num_predict: Optional[int] = 1024,
    ) -> dict[str, Any]:
        """One non-streamed chat call whose output is constrained to `schema`; returns the parsed object."""
        payload = self._payload(messages, stream=False, temperature=temperature, num_predict=num_predict, seed=7)
        payload["format"] = schema
        data = self._post("/api/chat", payload)
        content = _THINK_BLOCK.sub("", (data.get("message") or {}).get("content", "")).strip()
        if data.get("done_reason") == "length":
            raise LLMError("The model ran out of output tokens before finishing its JSON answer.")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMError(f"The model returned invalid JSON: {content[:200]!r}") from exc
        if not isinstance(parsed, dict):
            raise LLMError("The model returned JSON that is not an object.")
        return parsed

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        num_predict: Optional[int] = None,
    ) -> Iterator[tuple[str, str]]:
        """Stream a chat answer as ("content" | "thinking", text) pieces."""
        payload = self._payload(messages, stream=True, temperature=temperature, num_predict=num_predict)
        try:
            with httpx.stream("POST", f"{self.host}/api/chat", json=payload, timeout=self._timeout()) as resp:
                if resp.status_code >= 400:
                    raise self._http_error(resp.status_code, resp.read().decode("utf-8", "replace"))
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise LLMError(f"Ollama error: {chunk['error']}")
                    message = chunk.get("message") or {}
                    if message.get("thinking"):
                        yield "thinking", message["thinking"]
                    if message.get("content"):
                        yield "content", message["content"]
                    if chunk.get("done"):
                        return
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(self._unreachable_message()) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama did not respond within {self.timeout:g}s (model {self.model}).") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

    def status(self) -> dict[str, Any]:
        """Report reachability and whether the configured model is pulled (never raises)."""
        info: dict[str, Any] = {
            "host": self.host,
            "model": self.model,
            "reachable": False,
            "model_available": False,
            "installed_models": [],
            "error": None,
        }
        try:
            resp = httpx.get(f"{self.host}/api/tags", timeout=3.0)
            resp.raise_for_status()
            names = [m.get("name", "") for m in resp.json().get("models", [])]
        except httpx.HTTPError:
            info["error"] = self._unreachable_message()
            return info
        info["reachable"] = True
        info["installed_models"] = names
        info["model_available"] = self.model in names or f"{self.model}:latest" in names
        if not info["model_available"]:
            info["error"] = f"Model '{self.model}' is not pulled. Run: ollama pull {self.model}"
        return info

    def warm_up(self) -> None:
        """Load the model into memory ahead of the first request (an empty prompt only loads it)."""
        self._post(
            "/api/generate",
            {"model": self.model, "keep_alive": self.keep_alive, "options": {"num_ctx": self.num_ctx}},
        )

    # ----------------------------------------------------------------- internals

    def _payload(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool,
        temperature: float,
        num_predict: Optional[int],
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": temperature, "num_ctx": self.num_ctx}
        if num_predict:
            options["num_predict"] = num_predict
        if seed is not None:
            options["seed"] = seed
        return {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self.keep_alive,
            "options": options,
        }

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self.timeout, connect=5.0)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = httpx.post(f"{self.host}{path}", json=payload, timeout=self._timeout())
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(self._unreachable_message()) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama did not respond within {self.timeout:g}s (model {self.model}).") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise self._http_error(resp.status_code, resp.text)
        return resp.json()

    def _http_error(self, status_code: int, body: str) -> LLMError:
        detail = body
        try:
            detail = json.loads(body).get("error", body)
        except (json.JSONDecodeError, AttributeError):
            pass
        if status_code == 404 and "not found" in str(detail).lower():
            return LLMUnavailableError(f"Model '{self.model}' is not pulled. Run: ollama pull {self.model}")
        return LLMError(f"Ollama returned HTTP {status_code}: {detail}")

    def _unreachable_message(self) -> str:
        return f"Cannot reach Ollama at {self.host}. Start it with `ollama serve` (or open the Ollama app)."
