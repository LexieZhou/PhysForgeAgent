"""A local fake of Anthropic's ``POST /v1/messages`` for testing the real LiteLLM client.

It records every request body and answers from a queue of canned replies (JSON, SSE stream or
an HTTP error). Runs on 127.0.0.1 only: no real API calls.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest


@dataclass
class Reply:
    kind: str  # "json" | "sse" | "error"
    payload: Any
    status: int = 200
    stall_after: int | None = None  # sse: stop sending after this many events ...
    stall_s: float = 0.0  # ... and hold the connection open this long


@dataclass
class FakeAnthropic:
    base_url: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list)
    replies: queue.Queue[Reply] = field(default_factory=queue.Queue)

    def reply_json(self, payload: dict[str, Any]) -> None:
        self.replies.put(Reply("json", payload))

    def reply_sse(
        self, events: list[dict[str, Any]], *, stall_after: int | None = None, stall_s: float = 0.0
    ) -> None:
        self.replies.put(Reply("sse", events, stall_after=stall_after, stall_s=stall_s))

    def reply_error(self, status: int, message: str = "error") -> None:
        body = {"type": "error", "error": {"type": "api_error", "message": message}}
        self.replies.put(Reply("error", body, status))

    @property
    def last(self) -> dict[str, Any]:
        return self.requests[-1]


def message(
    content: list[dict[str, Any]],
    *,
    stop_reason: str = "end_turn",
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage or {"input_tokens": 10, "output_tokens": 5},
    }


def text_message(text: str, **kw: Any) -> dict[str, Any]:
    return message([{"type": "text", "text": text}], **kw)


def tool_use_message(
    tool_id: str, name: str, args: dict[str, Any], *, thinking: str = "plan", sig: str = "SIG"
) -> dict[str, Any]:
    return message(
        [
            {"type": "thinking", "thinking": thinking, "signature": sig},
            {"type": "text", "text": "Calling a tool."},
            {"type": "tool_use", "id": tool_id, "name": name, "input": args},
        ],
        stop_reason="tool_use",
    )


def stream_events(
    *, text: str, tool: tuple[str, str, str] | None, usage: dict[str, int]
) -> list[dict[str, Any]]:
    """SSE events for: thinking (with signature) + text + optional tool_use (id, name, json)."""
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {**message([], usage={**usage, "output_tokens": 1}), "stop_reason": None},
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "pl"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "an"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "SIGSTREAM"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 1},
    ]
    stop = "end_turn"
    if tool is not None:
        tool_id, name, args_json = tool
        half = len(args_json) // 2
        events += [
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": args_json[:half]},
            },
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": args_json[half:]},
            },
            {"type": "content_block_stop", "index": 2},
        ]
        stop = "tool_use"
    events += [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": usage["output_tokens"]},
        },
        {"type": "message_stop"},
    ]
    return events


def _handler(fake: FakeAnthropic) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["content-length"])
            fake.requests.append(json.loads(self.rfile.read(length)))
            try:
                reply = fake.replies.get_nowait()
            except queue.Empty:
                reply = Reply("error", {"error": {"message": "no reply queued"}}, 500)
            if reply.kind == "sse":
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for i, ev in enumerate(reply.payload):
                    if reply.stall_after is not None and i >= reply.stall_after:
                        time.sleep(reply.stall_s)  # a hung stream: open, but silent
                        return
                    self.wfile.write(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                return
            data = json.dumps(reply.payload).encode()
            self.send_response(reply.status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


@pytest.fixture
def fake_anthropic() -> Iterator[FakeAnthropic]:
    fake = FakeAnthropic()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(fake))  # a stalled reply can't block
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()
