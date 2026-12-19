"""Offline tests for calling Qwen and reading its answers (no network, no API key, no openai package needed).

Whole runs, and resuming them, are in test_run_experiment_qwen.py.

    python -m unittest discover -s tests
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import parser as result_parser  # noqa: E402
import qwen_api  # noqa: E402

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

class ContentInspectionMidStreamTest(unittest.TestCase):
    def test_mid_stream_content_inspection_counts_as_rejection(self):
        class APIError(Exception):  # stands in for the SDK's plain APIError, which has no status code
            pass

        self.assertTrue(qwen_api.is_rejection(APIError("Output data may contain inappropriate content.")))
        self.assertFalse(qwen_api.is_rejection(APIError("Connection reset")))

    def test_a_reason_the_error_message_leaves_out_is_still_found_and_logged(self):
        """In the runs of 2026-11-25 the message of a refusal was only "Error code: 400"; the reason is then in the body."""
        class BadRequestError(Exception):
            status_code = 400

            def __init__(self, body):
                super().__init__("Error code: 400")
                self.body = body

        refusal = BadRequestError('data: {"error":{"code":"data_inspection_failed","message":"..."}}')
        self.assertTrue(qwen_api.is_rejection(refusal))
        self.assertFalse(qwen_api.is_rejection(BadRequestError('data: {"error":{"code":"Arrearage"}}')))
        self.assertFalse(qwen_api.is_rejection(BadRequestError("")))
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "rejected.jsonl"
            qwen_api.log_rejection(log, "a", refusal)
            self.assertIn("data_inspection_failed", json.loads(log.read_text())["error"])


if __name__ == "__main__":
    unittest.main()
