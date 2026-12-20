"""Offline tests for calling Qwen and reading its answers (no network, no API key, no openai package needed).

Whole runs, and resuming them, are in test_run_experiment_qwen.py.

    python -m unittest discover -s tests
"""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import io
import json
import socket
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import parser as result_parser  # noqa: E402
import qwen_api  # noqa: E402
from answers import read_failure  # noqa: E402

SERVED = "qwen3.5-omni-plus-2026-03-15"  # a dated snapshot; Model Studio echoes the requested name
FIXTURES = REPO / "tests" / "fixtures"
GEMS_FIELDS = ["wonder", "transcendence", "tenderness", "peacefulness", "nostalgia", "joyful_activation", "power",
               "sadness", "tension"]


class QwenApiTest(unittest.TestCase):
    def test_retries_only_transient_errors(self) -> None:
        class ApiError(Exception):
            def __init__(self, status_code: int) -> None:
                self.status_code = status_code

        waits: list[float] = []
        outcomes = [ApiError(429), ApiError(503), {"ok": True}]

        def flaky(kwargs):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        self.assertEqual(qwen_api.call_with_retries(flaky, {}, sleep=waits.append), {"ok": True})
        self.assertEqual(len(waits), 2)
        with self.assertRaises(ApiError):  # a bad request is not retried
            qwen_api.call_with_retries(lambda kwargs: (_ for _ in ()).throw(ApiError(400)), {}, sleep=waits.append)
        self.assertEqual(len(waits), 2)

    def test_stream_is_joined(self) -> None:
        def chunk(content=None, reasoning=None, finish=None, usage=None):
            delta = types.SimpleNamespace(content=content, reasoning_content=reasoning)
            choices = [] if usage else [types.SimpleNamespace(delta=delta, finish_reason=finish)]
            return types.SimpleNamespace(id="r1", model=SERVED, choices=choices, usage=usage)

        usage = types.SimpleNamespace(model_dump=lambda: {"total_tokens": 9})
        result = qwen_api.collect_stream([chunk(reasoning="hmm"), chunk('{"joy": '), chunk("1}", finish="stop"), chunk(usage=usage)])
        self.assertEqual((result["text"], result["reasoning"], result["finish_reason"]), ('{"joy": 1}', "hmm", "stop"))
        self.assertEqual((result["model"], result["usage"]), (SERVED, {"total_tokens": 9}))

    def test_settings_come_from_env_file_not_code(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = Path(folder.name) / ".env"
        env.write_text("# comment\nDASHSCOPE_API_KEY='sk-test'\nexport QWEN_BASE_URL=https://example.invalid/v1\n")
        with mock.patch.object(qwen_api, "ENV_FILE", env), mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(qwen_api.api_settings(), ("sk-test", "https://example.invalid/v1"))
        with mock.patch.object(qwen_api, "ENV_FILE", env.with_name("missing")), mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY is not set"):
                qwen_api.api_settings()

    def test_recorded_real_qwen_output_still_parses(self) -> None:
        """Replay real answers from Model Studio (2026-11-24), not the fake's assumptions.

        tests/fixtures/qwen_raw_output_v1.jsonl holds three recorded lines, changed only
        in custom_id (placeholder ids) and, for Flash, qwen.reasoning (it quoted lyrics):
        1. qwen3.5-omni-plus without JSON mode: the answer is wrapped in ```json ... ```
        2. qwen3.5-omni-plus with JSON mode
        3. qwen3.8-omni-flash with JSON mode, which also returned reasoning text
        """
        index = result_parser.load_request_metadata_index(FIXTURES / "qwen_request_metadata_v1.csv")
        rows = result_parser.parse_output_jsonl_text(
            (FIXTURES / "qwen_raw_output_v1.jsonl").read_text(), job_id="j", request_metadata_index=index,
            run_columns={"backend": "qwen", "model_served": "", "settings_source": "s", "code_commit": "c",
                         "hardware": "alibaba_hosted"},
            schema_fields={"gems_felt_simple_v1__base": GEMS_FIELDS},
        )
        fenced, plus, flash = rows
        raw = [json.loads(line) for line in (FIXTURES / "qwen_raw_output_v1.jsonl").read_text().splitlines()]

        # Without JSON mode the real models fence their JSON, which the shared parser
        # deliberately does not read: flagged, never silently filled in.
        self.assertTrue(raw[0]["response"]["candidates"][0]["content"]["parts"][0]["text"].startswith("```json"))
        self.assertNotIn("response_format", raw[0]["qwen"]["sent"])
        self.assertTrue(fenced["schema_keys"].startswith("missing: " + ", ".join(GEMS_FIELDS)))
        self.assertEqual(fenced.get("answer_wonder", ""), "")

        # With JSON mode (what the backend now sends) both models parse cleanly.
        for row, line, model in ((plus, raw[1], "qwen3.5-omni-plus"), (flash, raw[2], "qwen3.8-omni-flash")):
            self.assertEqual(line["qwen"]["sent"]["response_format"], {"type": "json_object"})
            answer = json.loads(line["response"]["candidates"][0]["content"]["parts"][0]["text"])
            self.assertEqual(row["schema_keys"], "exact")
            self.assertEqual({field: row["answer_" + field] for field in GEMS_FIELDS}, {f: str(answer[f]) for f in GEMS_FIELDS})
            self.assertEqual((row["model_served"], row["backend"]), (model, "qwen"))
        self.assertEqual((plus["answer_wonder"], flash["answer_wonder"]), ("15.0", "61.0"))
        self.assertTrue(raw[2]["qwen"]["reasoning"])  # Flash thinks by default; Plus does not
        self.assertEqual(raw[1]["qwen"]["reasoning"], "")

class FailureTest(unittest.TestCase):
    def test_only_a_request_without_any_reply_is_sent_again_at_once(self) -> None:
        def error(name: str, status_code: int | None = None) -> Exception:
            made = type(name, (Exception,), {})("x")
            made.status_code = status_code
            return made

        for failure, again in ((error("RateLimitError", 429), True), (error("InternalServerError", 500), True),
                               (error("APIConnectionError"), True), (error("APITimeoutError"), True),
                               (error("BadRequestError", 400), False), (error("AuthenticationError", 401), False),
                               (error("APIError"), False), (qwen_api.IncompleteAnswer("broke off"), False)):
            call = mock.Mock(side_effect=failure)
            with self.subTest(type(failure).__name__), self.assertRaises(type(failure)):
                qwen_api.call_with_retries(call, {}, sleep=lambda seconds: None)
            self.assertEqual(call.call_count, 5 if again else 1)

    def test_a_reason_the_error_message_leaves_out_is_still_found_and_logged(self):
        """In the runs of 2026-11-25 the message of a refusal was only "Error code: 400"; the reason is then in the body."""
        class BadRequestError(Exception):
            status_code = 400

            def __init__(self, body):
                super().__init__("Error code: 400")
                self.body = body

        refusal = BadRequestError('data: {"error":{"code":"data_inspection_failed","message":"..."}}')
        for error, result in ((refusal, "refused"), (BadRequestError('data: {"error":{"code":"Arrearage"}}'), "error")):
            with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()):
                log = Path(folder) / "rejected.jsonl"
                qwen_api.log_failure(log, "a", error)
                record = json.loads(log.read_text())
            self.assertIn(error.body, record["error"])
            self.assertEqual(read_failure(record, others_answered=True).result, result)


class FakeModelStudio(http.server.BaseHTTPRequestHandler):
    """Accepts the request, sends one piece of an answer (server.sends), and ends well (server.ends_well) or loses the connection."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *arguments) -> None:
        pass

    def do_POST(self) -> None:
        self.server.times_asked += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        piece = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": SERVED, "choices": [
            {"index": 0, "delta": {"content": '{"joy": 5}'}, "finish_reason": "stop" if self.server.ends_well else None}]}
        line = f"data: {json.dumps(piece)}\n\n"
        if self.server.sends:
            self.wfile.write(f"{len(line):x}\r\n{line}\r\n".encode())
        if self.server.ends_well:
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)


@unittest.skipUnless(importlib.util.find_spec("openai"), "needs the openai package")
class RealPackageTest(unittest.TestCase):
    """The real openai package and a fake Qwen on this computer: how the package reports a problem is easy to guess wrongly."""

    def setUp(self) -> None:
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeModelStudio)
        self.server.times_asked, self.server.sends, self.server.ends_well = 0, True, True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self) -> dict:
        # A proxy set on this computer must not be used for an address on it.
        with mock.patch.dict("os.environ", {"NO_PROXY": "127.0.0.1"}):
            call = qwen_api.build_openai_call("test", f"http://127.0.0.1:{self.server.server_port}/v1")
            return qwen_api.call_with_retries(call, {"model": SERVED, "messages": [{"role": "user", "content": "x"}], "stream": True},
                                              sleep=lambda seconds: None)

    def test_an_answer(self) -> None:
        self.assertEqual((self.ask()["text"], self.server.times_asked), ('{"joy": 5}', 1))

    def test_an_answer_that_breaks_off_is_not_asked_again(self) -> None:
        self.server.ends_well = False
        for sends in (True, False):  # False: Qwen accepted the request, but the connection was lost before the first word
            with self.subTest(sends):
                self.server.times_asked, self.server.sends = 0, sends
                with self.assertRaises(qwen_api.IncompleteAnswer) as broke_off:
                    self.ask()
                self.assertEqual(self.server.times_asked, 1)
                self.assertFalse(broke_off.exception.never_reached)

    def test_without_a_connection_we_know_that_nothing_was_sent(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        with self.assertRaises(Exception) as failed:
            self.ask()
        self.assertEqual(type(failed.exception).__name__, "APIConnectionError")
        self.assertTrue(failed.exception.never_reached)


if __name__ == "__main__":
    unittest.main()
