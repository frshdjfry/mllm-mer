"""Offline tests for the gpt backend (no network, no API key, no openai package needed).

    python -m unittest discover -s tests
"""

from __future__ import annotations

import base64
import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cli  # noqa: E402
import gpt_api  # noqa: E402
from collect import run_collect_results, run_rebuild_results  # noqa: E402
from registry import read_registry  # noqa: E402
from submit import run_submit_gpt_experiment  # noqa: E402

PROMPT = """prompt_id: test_simple_v1
kind: simple
prompt_text: |
  Rate the felt emotions of this song from 0 to 100.
  Return JSON with "joy" and "sadness".
response_schema:
  joy: number
  sadness: number
"""
SERVED = "gpt-6.3-astra"


class FakeGpt:
    """Stands in for OpenAI's Responses API: echoes what it was sent, as JSON."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls: list[dict] = []
        self.fail_on_call = fail_on_call

    def __call__(self, kwargs: dict) -> dict:
        self.calls.append(kwargs)
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("connection dropped")
        content = kwargs["input"][0]["content"]
        audio_url = next(part for part in content if part["type"] == "input_audio")["audio_url"]
        heard = base64.b64decode(audio_url.split(",", 1)[1]).decode()
        answer = {"joy": 70, "sadness": 5, "heard": heard, "top_p_seen": kwargs.get("top_p")}
        return {"id": f"resp-{len(self.calls)}", "model": kwargs["model"], "finish_reason": "completed",
                "text": json.dumps(answer), "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}


class GptTestBase(unittest.TestCase):
    """Temporary audio folder, prompt and registry, plus submit/results helpers."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.audio = self.tmp / "audio"
        self.audio.mkdir()
        for name in ("a1.wav", "b2.mp3"):
            (self.audio / name).write_bytes(name.encode())  # content = its own name, to check pairing
        self.prompt = self.tmp / "prompt.yaml"
        self.prompt.write_text(PROMPT)
        self.registry = self.tmp / "outputs" / "registry" / "experiments_registry.csv"
        self.artifacts = self.tmp / "outputs" / "experiments"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def submit(self, fake: FakeGpt, **kwargs) -> str:
        settings = {"trials": 2, "temperature": 1.0, "base_seed": 10, "top_p": 0.9, **kwargs}
        return run_submit_gpt_experiment(
            dataset_dir=str(self.audio), prompt_spec_path=str(self.prompt), model=SERVED,
            registry_path=self.registry, local_artifacts_root=self.artifacts,
            client=gpt_api.GptApiClient(call=fake), **settings,
        )

    def results(self, experiment_id: str) -> list[dict]:
        with open(self.artifacts.parent / "experiment_results" / f"{experiment_id}.csv", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))


class GptBackendTest(GptTestBase):
    def test_request_translation(self) -> None:
        request = {"custom_id": "x", "request": {"model": "gpt-6.3-astra", "contents": [{"role": "user", "parts": [
            {"text": "Rate it."}, {"file_data": {"mime_type": "audio/mpeg", "file_uri": str(self.audio / "b2.mp3")}}]}],
            "generationConfig": {"temperature": 0.7, "seed": 3, "topP": 0.9}}}
        kwargs = gpt_api.request_to_responses_kwargs(request)
        content = kwargs["input"][0]["content"]
        self.assertEqual([part["type"] for part in content], ["input_text", "input_audio"])  # order kept
        self.assertEqual(content[1]["audio_url"], "data:audio/mpeg;base64," + base64.b64encode(b"b2.mp3").decode())
        self.assertEqual((kwargs["model"], kwargs["temperature"], kwargs["top_p"]), ("gpt-6.3-astra", 0.7, 0.9))
        self.assertNotIn("seed", kwargs)  # the Responses API has no seed parameter
        self.assertNotIn("text", kwargs)  # the request did not ask for JSON
        self.assertNotIn("input", gpt_api.sent_settings(kwargs))  # audio is never copied into the logs

        request["request"]["generationConfig"]["responseMimeType"] = "application/json"
        request["request"]["generationConfig"]["responseSchema"] = {
            "type": "OBJECT", "properties": {"joy": {"type": "NUMBER"}}, "required": ["joy"],
        }
        kwargs = gpt_api.request_to_responses_kwargs(request)
        self.assertEqual(kwargs["text"]["format"], {
            "type": "json_schema", "name": "response", "strict": True,
            "schema": {"type": "object", "properties": {"joy": {"type": "number"}},
                       "required": ["joy"], "additionalProperties": False},
        })

        del request["request"]["generationConfig"]["topP"]
        kwargs = gpt_api.request_to_responses_kwargs(request)
        self.assertNotIn("top_p", kwargs)  # not given: not sent

    def test_remote_uris_and_oversized_audio_are_rejected(self) -> None:
        request = {"custom_id": "x", "request": {"model": "m", "contents": [{"role": "user", "parts": [
            {"file_data": {"file_uri": "gs://bucket/a1.wav"}}]}]}}
        with self.assertRaisesRegex(ValueError, "local audio files"):
            gpt_api.request_to_responses_kwargs(request)
        with mock.patch.object(gpt_api, "MAX_BASE64_BYTES", 8):
            with self.assertRaisesRegex(ValueError, "too large"):
                gpt_api.audio_part(str(self.audio / "a1.wav"))

    def test_unsupported_audio_format_is_rejected(self) -> None:
        (self.audio / "c3.flac").write_bytes(b"x")  # Astra has no FLAC support, unlike the qwen backend
        with self.assertRaisesRegex(ValueError, "Unsupported audio format"):
            gpt_api.check_audio(str(self.audio / "c3.flac"))

    def test_end_to_end_submit_and_collect(self) -> None:
        fake = FakeGpt()
        experiment_id = self.submit(fake)
        self.assertEqual(len(fake.calls), 4)  # 2 files x 2 trials
        record = read_registry(self.registry)[0]
        self.assertEqual((record.backend, record.model, record.status), ("gpt", SERVED, "JOB_STATE_SUCCEEDED"))
        experiment_dir = self.artifacts / experiment_id
        spec = json.loads((experiment_dir / "experiment_spec.json").read_text())
        self.assertIn("seed", spec["unset_generation_settings"])
        info = json.loads((experiment_dir / "results" / "run_info.json").read_text())
        self.assertEqual((info["requests"], info["models_served"]), (4, [SERVED]))
        self.assertEqual(info["usage_totals_this_run"]["total_tokens"], 480)

        self.assertEqual(run_collect_results(self.registry, self.artifacts, project=None, location="global"), [experiment_id])
        rows = self.results(experiment_id)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(Path(row["file_uri"]).name, row["answer_heard"])  # right audio went with right request
            self.assertEqual((row["top_p"], row["answer_top_p_seen"]), ("0.9", "0.9"))
            self.assertEqual((row["backend"], row["model_served"], row["hardware"]), ("gpt", SERVED, "openai_hosted"))
            self.assertEqual(row["schema_keys"], "extra: heard, top_p_seen")

        raw = (experiment_dir / "results" / "raw_output.jsonl").read_text()
        self.assertNotIn("base64", raw)  # sent settings are logged, the audio is not
        self.assertIn('"type": "json_schema"', raw)  # prompt specs always ask for JSON
        raw_before = raw
        self.assertEqual(run_rebuild_results(self.registry, self.artifacts), [experiment_id])
        self.assertEqual((experiment_dir / "results" / "raw_output.jsonl").read_text(), raw_before)

    def test_unset_top_p_is_marked_model_default(self) -> None:
        experiment_id = self.submit(FakeGpt(), top_p=None, base_seed=None, trials=1)
        run_collect_results(self.registry, self.artifacts, project=None, location="global")
        for row in self.results(experiment_id):
            self.assertEqual(row["top_p"], "model_default")

    def test_stopped_run_resumes_without_paying_twice(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            experiment_id = self.submit(FakeGpt(fail_on_call=3))
        self.assertIn("Resume with", stderr.getvalue())
        record = read_registry(self.registry)[0]
        self.assertEqual(record.status, gpt_api.STOPPED)
        results = self.artifacts / experiment_id / "results"
        self.assertTrue((results / gpt_api.FAILURE_FILENAME).is_file())
        # Not finished, so collect leaves it pending instead of closing it.
        self.assertEqual(run_collect_results(self.registry, self.artifacts, project=None, location="global"), [])
        self.assertEqual(read_registry(self.registry)[0].result_collected, "false")

        resumed = FakeGpt()
        gpt_api.run(Path(record.input_jsonl_uri), results / gpt_api.OUTPUT_FILENAME, call=resumed)
        self.assertEqual(len(resumed.calls), 2)  # only the two unanswered requests
        self.assertFalse((results / gpt_api.FAILURE_FILENAME).exists())
        self.assertEqual(run_collect_results(self.registry, self.artifacts, project=None, location="global"), [experiment_id])
        self.assertEqual(len(self.results(experiment_id)), 4)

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

        self.assertEqual(gpt_api.call_with_retries(flaky, {}, sleep=waits.append), {"ok": True})
        self.assertEqual(len(waits), 2)
        with self.assertRaises(ApiError):  # a bad request is not retried
            gpt_api.call_with_retries(lambda kwargs: (_ for _ in ()).throw(ApiError(400)), {}, sleep=waits.append)
        self.assertEqual(len(waits), 2)

    def test_settings_come_from_env_file_not_code(self) -> None:
        env = self.tmp / ".env"
        env.write_text("# comment\nOPENAI_API_KEY='sk-test'\nexport OPENAI_BASE_URL=https://example.invalid/v1\n")
        with mock.patch.object(gpt_api, "ENV_FILE", env), mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(gpt_api.api_settings(), ("sk-test", "https://example.invalid/v1"))
        with mock.patch.object(gpt_api, "ENV_FILE", self.tmp / "missing"), mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY is not set"):
                gpt_api.api_settings()

    def test_cli_requires_gpt_flags(self) -> None:
        for argv, message in [
            (["--prompt-spec", "p", "--trials", "1", "--model", "gpt-6.3-astra"], "--dataset-dir is required with --backend gpt"),
            (["--prompt-spec", "p", "--trials", "1", "--dataset-dir", "d"], "--model is required with --backend gpt"),
        ]:
            stderr = io.StringIO()
            with mock.patch.object(sys, "argv", ["cli.py", "submit-experiment", "--backend", "gpt", *argv]), redirect_stderr(stderr):
                with self.assertRaises(SystemExit):
                    cli.main()
            self.assertIn(message, stderr.getvalue())


class ApiStatusError(Exception):
    """Like openai.APIStatusError: carries the HTTP status."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}: rejected")
        self.status_code = status_code


class GptRejectionTest(GptTestBase):
    def test_a_rejected_request_is_logged_and_the_run_goes_on(self) -> None:
        class RejectsOne(FakeGpt):
            def __call__(self, kwargs):
                if len(self.calls) == 1:
                    self.calls.append(kwargs)
                    raise ApiStatusError(400)
                return super().__call__(kwargs)

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            experiment_id = self.submit(RejectsOne(), trials=2)
            self.assertEqual(read_registry(self.registry)[0].status, "JOB_STATE_SUCCEEDED")
            run_collect_results(self.registry, self.artifacts, project=None, location="global")
        self.assertEqual(len(self.results(experiment_id)), 3)  # 4 requests, 1 rejected
        rejected = (self.artifacts / experiment_id / "results" / gpt_api.REJECTED_FILENAME).read_text()
        self.assertEqual(json.loads(rejected)["status_code"], 400)
        self.assertIn("1 requests in", stderr.getvalue())  # collect warns about the missing row

    def test_rejections_before_any_answer_stop_the_run(self) -> None:
        class RejectsAll(FakeGpt):
            def __call__(self, kwargs):
                self.calls.append(kwargs)
                raise ApiStatusError(400)

        fake = RejectsAll()
        with redirect_stderr(io.StringIO()):
            self.submit(fake, trials=2)
        self.assertEqual(len(fake.calls), gpt_api.MAX_REJECTED_BEFORE_ANY_ANSWER)
        self.assertEqual(read_registry(self.registry)[0].status, gpt_api.STOPPED)

    def test_content_filtered_response_counts_as_rejection(self) -> None:
        import types

        response = types.SimpleNamespace(
            id="resp-1", model=SERVED, status="incomplete",
            incomplete_details=types.SimpleNamespace(reason="content_filter"),
            usage=None, output_text="",
        )
        with self.assertRaises(gpt_api.ContentFiltered):
            gpt_api.extract_result(response)
        self.assertTrue(gpt_api.is_rejection(gpt_api.ContentFiltered("x")))

    def test_finished_run_is_not_run_again(self) -> None:
        experiment_id = self.submit(FakeGpt(), trials=1)
        record = read_registry(self.registry)[0]
        requests = Path(record.input_jsonl_uri)
        output = self.artifacts / experiment_id / "results" / gpt_api.OUTPUT_FILENAME
        before = output.read_text()
        again = FakeGpt()
        with self.assertRaisesRegex(ValueError, "already exists"):
            gpt_api.run(requests, output, call=again)
        self.assertEqual((len(again.calls), output.read_text()), (0, before))  # nothing re-billed or replaced


if __name__ == "__main__":
    unittest.main()
