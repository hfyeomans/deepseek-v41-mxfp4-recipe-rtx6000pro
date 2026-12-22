#!/usr/bin/env python3
"""Readiness CLI with a fake clock, endpoint, log scan and shard cleanup."""
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("wait_ready", Path(__file__).resolve().parents[1] / "wait-ready.py")
wr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wr)
from openai_client import StreamResult, auth_headers  # noqa: E402


def reply(text, tokens=13, finish="stop"):
    return StreamResult(text, 0.1, 0.2, 1, tokens, finish, 1)


class WaitReadyTest(unittest.TestCase):
    def probe(self, *args, models=("other", "configured"), replies=None, cleanup=(46, 0), running=True, mtp="off", key=""):
        cfg = dict(BIND_ADDRESS="0.0.0.0", PORT="8123", SERVED_MODEL_NAME="configured", CONTAINER_NAME="server",
                   API_KEY_FILE=key, HF_MODEL_DIR="unused", SNAPSHOT="rev", CHUNKED_PREFILL_SIZE="4096")
        if "tp3" in args:
            cfg["TP3_MTP"] = mtp
        responses = iter(replies if replies is not None else [reply("yes"), reply("DONE", 5109)])
        self.events = []
        self.now = 0

        def step(name, *details):
            self.events.append((name, *details))
            self.now += 1

        def sleep(seconds):
            self.events.append(("sleep", seconds))
            self.now += seconds

        def get_json(url, timeout=10):
            self.auth = auth_headers()
            step("models", url, timeout)
            return {"data": [{"id": model} for model in models]}

        def chat(url, model, messages, *, max_tokens, timeout, extra=None, temperature=0.):
            self.extra = extra
            self.temperature = temperature
            step("chat", url, model, max_tokens, timeout, len(messages[0]["content"].split()))
            result = next(responses)
            if isinstance(result, Exception):
                raise result
            return result

        def drop(directory, snapshot):
            step("drop", directory, snapshot)
            if isinstance(cleanup, Exception):
                raise cleanup
            return cleanup

        def inspect(cmd, *, timeout, **kwargs):
            step("inspect", cmd, timeout)
            return SimpleNamespace(returncode=0, stdout="true\n" if running else "false\n")

        clock = SimpleNamespace(monotonic=lambda: self.now, sleep=sleep)
        with patch.object(sys, "argv", ["wait-ready.py", "--timeout", "8", *args]), \
             patch.dict(os.environ, {}, clear=True), \
             patch.object(wr.serve_config, "resolve", return_value=cfg), \
             patch.object(wr.subprocess, "run", inspect), \
             patch.multiple(wr, time=clock, get_json=get_json, chat_stream=chat, drop_stale_shard_cache=drop,
                            warn_pool_cap=lambda container: step("logs", container)), \
             redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = wr.main()
        self.out, self.err = out.getvalue(), err.getvalue()
        self.steps = [e[0] for e in self.events]
        return status

    def test_profile_key_only_goes_to_the_profile_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "key"
            key.write_text("private-probe\n")
            key.chmod(0o600)
            for recipe in ("tp2", "tp3"):
                args = ("--recipe", recipe, "--no-prime", "--keep-shard-cache")
                self.assertEqual(self.probe(*args, key=str(key), replies=[reply("READY")]), 0)
                self.assertEqual(self.auth, {"Authorization": "Bearer private-probe"})
                self.assertEqual(self.probe(*args, "--url", "http://other", key=str(key), replies=[reply("READY")]), 0)
                self.assertEqual(self.auth, {})
            key.chmod(0o644)
            self.assertEqual(self.probe(*args, key=str(key)), 2)
            self.assertFalse(self.events)

    def test_tp3_requires_a_correct_stream_without_tp2_cache_work(self):
        self.assertEqual(self.probe("--recipe", "tp3", "--strict", replies=[reply(" READY\n")]), 0)
        self.assertEqual(self.extra, {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(self.temperature, 0)
        self.assertEqual(self.steps, ["models", "chat"])
        self.assertIn("ready:", self.out)
        self.assertEqual(self.probe("--recipe", "tp3", "--strict", mtp="adaptive", replies=[reply("READY")]), 0)
        self.assertEqual(self.temperature, 0.2)
        self.assertEqual(self.steps, ["models", "chat"])
        self.assertEqual(self.probe("--recipe", "tp3", "--url", "http://override", "--container", "",
                                    "--keep-shard-cache", mtp="adaptive", replies=[reply("READY")]), 0)
        self.assertEqual(self.temperature, 0.2)
        for bad in [reply("other"), reply("READY", finish="length"), reply("READY", finish=None)]:
            self.assertNotEqual(self.probe("--recipe", "tp3", "--strict", replies=[bad], running=False), 0)
            self.assertNotIn("ready:", self.out)
            self.assertNotIn("drop", self.steps)

    def test_strict_overrides_and_remaining_budget(self):
        url = "http://override"
        self.assertEqual(self.probe("--strict", "--url", url, "--container", "box", "--model", "other"), 0)
        self.assertEqual(self.events, [
            ("models", url + "/v1/models", 8), ("chat", url, "other", 8, 7, 6),
            ("logs", "box"), ("drop", "unused", "rev"), ("chat", url, "other", 4, 4, 2554),
        ])
        self.assertLess(self.out.index("primed:"), self.out.index("ready:"))

    def test_only_initial_completion_retries(self):
        replies = [ConnectionError(), reply(" "), reply("partial", finish=None), reply("OK"), reply("DONE", 5109)]
        self.assertEqual(self.probe("--strict", "--timeout", "20", "--interval", "1", replies=replies), 0)
        self.assertEqual(self.steps, ["models", "chat", "inspect", "sleep"] * 3 + ["models", "chat", "logs", "drop", "chat"])
        for event in self.events:
            if event[0] == "chat":
                self.assertEqual(event[1:3], ("http://127.0.0.1:8123", "configured"))

    def test_exited_container_stops_before_retry(self):
        self.assertEqual(self.probe("--strict", "--container", "abc123", replies=[ConnectionError()], running=False), 1)
        self.assertEqual(self.steps, ["models", "chat", "inspect"])
        self.assertEqual(self.events[-1], ("inspect", ["docker", "inspect", "-f", "{{.State.Running}}", "abc123"], 6))
        self.assertIn("abc123", self.err)
        self.assertNotIn("ready:", self.out)

    def test_wrong_model_never_probed_or_primed(self):
        self.assertEqual(self.probe("--strict", models=("other",)), 1)
        self.assertEqual(self.steps, ["models", "inspect", "sleep"])
        self.assertEqual(self.now, 8)
        self.assertIn("configured", self.err)

    def test_deadline_at_each_stage(self):
        stages = ["models", "chat", "logs", "drop", "chat"]
        for seconds in range(len(stages) + 1):
            with self.subTest(seconds=seconds), patch.object(wr, "prime", wraps=wr.prime) as prime:
                self.assertEqual(self.probe("--strict", "--timeout", str(seconds)), 1)
                self.assertEqual(self.steps, stages[:seconds])
                self.assertEqual(prime.call_count, 1 if seconds == 5 else 0)
                self.assertNotIn("ready:", self.out)
                self.assertIn("timeout", self.err.lower())

    def test_cleanup_failure_stops_before_prime(self):
        for failure in [OSError("cannot advise"), (0, 0)]:
            with self.subTest(failure=failure):
                self.assertEqual(self.probe("--strict", cleanup=failure), 1)
                self.assertEqual(self.steps, ["models", "chat", "logs", "drop"])
                self.assertNotIn("ready:", self.out)

    def test_failed_or_unproven_prime_is_terminal(self):
        for failure in [TimeoutError(), reply(" ", 5109), reply("DONE", None), reply("DONE", 4096),
                        reply("DONE", 8192), reply("DONE", 5109.5), reply("DONE", 5109, "abort")]:
            with self.subTest(failure=failure):
                self.assertEqual(self.probe("--strict", replies=[reply("OK"), failure]), 1)
                self.assertEqual(self.steps, ["models", "chat", "logs", "drop", "chat"])
                self.assertNotIn("ready:", self.out)
                self.assertNotIn("primed:", self.out)

    def test_strict_cannot_skip_required_steps(self):
        for flag in ("--no-prime", "--keep-shard-cache"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit) as exc:
                self.probe("--strict", flag)
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(self.events, [])

    def test_standalone_keeps_discovery_warnings_and_skip_flags(self):
        self.assertEqual(self.probe(cleanup=OSError(), replies=[reply("OK"), ConnectionError()]), 0)
        self.assertIn("ready: model=other", self.out)
        self.assertEqual(self.out.count("WARNING"), 2)
        self.assertEqual(self.probe("--no-prime", "--keep-shard-cache"), 0)
        self.assertEqual(self.steps, ["models", "chat", "logs"])


if __name__ == "__main__":
    unittest.main()
