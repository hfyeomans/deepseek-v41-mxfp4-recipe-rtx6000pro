#!/usr/bin/env python3
"""Tests for openai_client.py against a fake SSE server on localhost."""
from __future__ import annotations

import json
import runpy
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openai_client import StreamResult, auth_headers, chat_stream  # noqa: E402

RECEIVED: list[dict] = []
RECEIVED_AUTH: list[str | None] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        RECEIVED.append(body)
        RECEIVED_AUTH.append(self.headers.get("Authorization"))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        # reasoning delta first (must not count as content but is the first token, so it
        # sets the TTFT), then 3 content events carrying 5 tokens total per usage, then
        # usage-only chunk
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "thinking..."}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "lo wor"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "ld"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 5}},
        ]
        for i, c in enumerate(chunks):
            if i == 0:
                time.sleep(0.05)  # TTFT
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


def test_stream_parsing_and_request_shape():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        r = chat_stream(url, "m", [{"role": "user", "content": "hi"}], max_tokens=8, thinking=False, extra={"min_tokens": 8})
    finally:
        srv.shutdown()
    assert r.text == "Hello world", r.text
    assert r.reasoning == "thinking...", r.reasoning
    assert r.stream_token_events == 4
    assert r.completion_tokens == 5 and r.prompt_tokens == 11
    assert r.finish_reason == "stop"
    assert r.ttft_s >= 0.045, r.ttft_s
    assert r.total_s >= r.ttft_s
    body = RECEIVED[-1]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["chat_template_kwargs"] == {"thinking": False}
    assert body["min_tokens"] == 8 and body["max_tokens"] == 8


def test_decode_gaps_exclude_ttft_and_usage():
    bench = runpy.run_path(str(Path(__file__).with_name("bench-decode.py")))
    with HTTPServer(("127.0.0.1", 0), Handler) as srv:
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            # Batch start, request start, four streamed events, request end, batch end.
            with patch("time.perf_counter", side_effect=[0, 1, 4, 4.125, 4.625, 4.875, 6, 7]):
                row = bench["one_run"](f"http://127.0.0.1:{srv.server_port}", "m", 1, 5, 0)
        finally:
            srv.shutdown()
    assert row["ttft_s"] == [3]
    assert row["stream_gap_count"] == 3
    assert row["p95_stream_gap_ms"] == 500


def test_tp3_first_packet_is_neither_first_read_nor_first_text():
    # The kernel received headers before the client ran. The first event only sets the role.
    times = [ms * 1_000_000 for ms in (1000, 1009, 1009, 1025, 1038, 1040)]
    with patch("http.client.HTTPConnection") as http, patch("time.perf_counter_ns", side_effect=times), \
            patch("time.time_ns", side_effect=[12_000_000_000, 12_009_000_000]):
        bench = runpy.run_path(str(Path(__file__).with_name("bench-tp3-stream.py")))
        conn = http.return_value
        cmsg = (socket.SOL_SOCKET, bench["SO_TIMESTAMPNS_NEW"], struct.pack("=qq", 12, 2_000_000))
        conn.sock.recvmsg.return_value = (b"H", [cmsg], 0, None)
        response = conn.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.headers.get_content_type.return_value = "text/event-stream"
        response.__iter__.return_value = [
            b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n',
            b'data: {"choices":[{"delta":{"content":"yes"},"finish_reason":"length"}],'
            b'"usage":{"completion_tokens":1,"prompt_tokens":12}}\n',
            b'data: [DONE]\n',
        ]
        row, = bench["wave"](["Ready?"], 1, 0, "test", 0)
    assert [row[k] for k in ("packet_ms", "http_ms", "sse_ms", "ttft_ms")] == [2, 9, 25, 38]
    assert not row["first_event_has_content"] and row["updates"] == 1


def test_api_key_file_sets_bearer_on_every_request():
    """T3.35: a serve launched with API_KEY_FILE answers 401 to bare calls, so the evidence
    scripts must send the file's token (whitespace-stripped); a literal API_KEY wins over the
    file; with neither set no Authorization header is sent."""
    import os
    import tempfile
    key_file = Path(tempfile.mkdtemp()) / "key"
    key_file.write_text("sk-local-test \n")
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        os.environ["API_KEY_FILE"] = str(key_file)
        assert auth_headers() == {"Authorization": "Bearer sk-local-test"}
        chat_stream(url, "m", [{"role": "user", "content": "hi"}], max_tokens=1)
        assert RECEIVED_AUTH[-1] == "Bearer sk-local-test", RECEIVED_AUTH[-1]
        os.environ["API_KEY"] = "literal-wins"
        assert auth_headers() == {"Authorization": "Bearer literal-wins"}
    finally:
        os.environ.pop("API_KEY_FILE", None)
        os.environ.pop("API_KEY", None)
        srv.shutdown()
    assert auth_headers() == {}


def test_decode_tps_uses_usage_and_excludes_ttft():
    r = StreamResult(text="", ttft_s=1.0, total_s=3.0, completion_tokens=201, prompt_tokens=1, finish_reason="length", stream_token_events=50)
    # 200 inter-token intervals over 2.0 s of decode
    assert abs(r.decode_tps() - 100.0) < 1e-9
    r2 = StreamResult(text="", ttft_s=1.0, total_s=3.0, completion_tokens=None, prompt_tokens=1, finish_reason=None, stream_token_events=51)
    assert abs(r2.decode_tps() - 25.0) < 1e-9
    r3 = StreamResult(text="", ttft_s=1.0, total_s=1.5, completion_tokens=1, prompt_tokens=1, finish_reason=None, stream_token_events=1)
    assert r3.decode_tps() is None
    # R27: usage says 512 tokens but nothing was streamed (ttft_s == total_s): not 5e11 tok/s, None
    r4 = StreamResult(text="", ttft_s=3.0, total_s=3.0, completion_tokens=512, prompt_tokens=1, finish_reason="stop", stream_token_events=0)
    assert r4.decode_tps() is None


if __name__ == "__main__":
    for fn in (test_stream_parsing_and_request_shape, test_api_key_file_sets_bearer_on_every_request,
               test_decode_tps_uses_usage_and_excludes_ttft, test_decode_gaps_exclude_ttft_and_usage,
               test_tp3_first_packet_is_neither_first_read_nor_first_text):
        fn()
        print(f"ok {fn.__name__}")
