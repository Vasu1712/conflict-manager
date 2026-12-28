"""A stand-in for OllamaClient so the LLM code paths can be tested without a model."""

from __future__ import annotations

from typing import Any, Iterator, Optional


class FakeLLM:
    """Replays canned replies and records every prompt it receives."""

    model = "fake-model"

    def __init__(self, json_replies: Optional[list[Any]] = None, stream_replies: Optional[list[str]] = None) -> None:
        self.json_replies = list(json_replies or [])
        self.stream_replies = list(stream_replies or [])
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    def chat_json(self, messages, schema, *, temperature=0.0, num_predict=None) -> dict[str, Any]:
        self.calls.append(("json", messages))
        reply = self.json_replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def chat_stream(self, messages, *, temperature=0.2, num_predict=None) -> Iterator[tuple[str, str]]:
        self.calls.append(("stream", messages))
        text = self.stream_replies.pop(0) if self.stream_replies else "OK."
        for i in range(0, len(text), 6):
            yield "content", text[i : i + 6]

    def status(self) -> dict[str, Any]:
        return {
            "host": "fake",
            "model": self.model,
            "reachable": True,
            "model_available": True,
            "installed_models": [self.model],
            "error": None,
        }

    def prompt_text(self) -> str:
        """Everything that was sent to the model, across all calls."""
        return "\n".join(m["content"] for _, messages in self.calls for m in messages)


def extraction(**fields: Any) -> dict[str, Any]:
    """A complete extraction reply with defaults for the fields a test does not care about."""
    reply: dict[str, Any] = {
        "matter_summary": "Summary.",
        "prospective_client": "",
        "client_contacts": [],
        "adverse_parties": [],
        "other_involved_parties": [],
        "unnamed_parties": [],
        "practice_area": "Corporate",
        "deadline": "",
        "process_override_requests": [],
    }
    reply.update(fields)
    return reply
