"""Tests of sending and collecting a GPT run, against a pretend OpenAI. Nothing is really sent."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import wave
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cli  # noqa: E402
import collect  # noqa: E402
import openai_batch  # noqa: E402
import run_experiment  # noqa: E402
from experiment import build_experiment  # noqa: E402
from openai_batch import OpenAIBatchClient  # noqa: E402
from registry import read_registry  # noqa: E402
from run_experiment import prepare_run, send_run  # noqa: E402

MODEL = "gpt-6.3-astra"
NOW = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
EXPERIMENT = "example__test_v1__20260102T0304"
RUN = f"{MODEL}__20260102T0304"
A1, A2, B1 = "a__test_v1__t1", "a__test_v1__t2", "b__test_v1__t1"
PROMPT = "prompt_id: test_v1\nkind: simple\nprompt_text: |\n  Rate joy from 0 to 100.\nresponse_schema:\n  joy: number\n"


class FakeOpenAI:
    """Keeps what it is given. Files and jobs are numbered in the order they come."""

    def __init__(self) -> None:
        self.uploads: list[dict] = []
        self.contents: dict[str, bytes] = {}
        self.jobs: list[SimpleNamespace] = []
        self.upload_error: BaseException | None = None
        self.job_error: BaseException | None = None
        self.max_retries = 5
        self.files = SimpleNamespace(create=self.upload, content=lambda file_id: SimpleNamespace(content=self.contents[file_id]))
        self.batches = SimpleNamespace(create=self.create_job, retrieve=lambda job_id: next(job for job in self.jobs if job.id == job_id))

    def with_options(self, max_retries: int) -> FakeOpenAI:
        self.max_retries = max_retries
        return self

    def upload(self, file: tuple[str, bytes], purpose: str, expires_after: dict) -> SimpleNamespace:
        if self.upload_error and len(self.uploads) == 1:  # the second upload fails
            raise self.upload_error
        file_id = f"file-{len(self.uploads) + 1}"
        self.uploads.append({"id": file_id, "name": file[0], "purpose": purpose, "expires_after": expires_after})
        self.contents[file_id] = file[1]
        return SimpleNamespace(id=file_id)

    def create_job(self, **arguments) -> SimpleNamespace:
        if self.job_error:
            raise self.job_error
        job = SimpleNamespace(id=f"batch_{len(self.jobs) + 1}", status="validating", output_file_id=None, error_file_id=None,
                              errors=None, asked=arguments, max_retries=self.max_retries)
        self.jobs.append(job)
        return job

    def finish(self, status: str = "completed", answers: list[dict] = (), failures: list[dict] = ()) -> None:
        job = self.jobs[-1]
        job.status = status
        for kind, lines in (("output_file_id", answers), ("error_file_id", failures)):
            if lines:
                setattr(job, kind, f"{job.id}-{kind}")
                self.contents[f"{job.id}-{kind}"] = "\n".join(json.dumps(line) for line in lines).encode()  # no "\n" at the end


def api_error(status_code: int) -> Exception:
    """As the openai package raises it: the number is in status_code, and code is a word."""
    error = type("APIStatusError", (Exception,), {})("refused")
    error.status_code, error.code = status_code, "some_code"
    return error


def answer(request_id: str, text: str = '{"joy": 5}') -> dict:
    return {"id": "batch_req_1", "custom_id": request_id, "error": None, "response": {"status_code": 200, "body": {
        "status": "completed", "model": MODEL, "usage": {"input_tokens": 10, "output_tokens": 4, "output_tokens_details": {"reasoning_tokens": 1}},
        "output": [{"type": "message", "phase": "final_answer", "content": [{"type": "output_text", "text": text}]}]}}}


def failure(request_id: str, code: str) -> dict:
    return {"id": "batch_req_2", "custom_id": request_id, "response": None, "error": {"code": code, "message": "Explained."}}


class GptRunTest(unittest.TestCase):
    """Two songs; the first is asked twice."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root, self.registry, self.audio = self.tmp / "experiments", self.tmp / "jobs.csv", self.tmp / "audio"
        self.audio.mkdir()
        rows = ["item_id,audio_path,sha256,trials"]
        self.sha256 = {}
        for name, trials in (("a", 2), ("b", 1)):
            with wave.open(str(self.audio / f"{name}.wav"), "wb") as handle:
                handle.setparams((1, 2, 8000, 0, "NONE", ""))
                handle.writeframes(name.encode() * 16000)
            self.sha256[name] = hashlib.sha256((self.audio / f"{name}.wav").read_bytes()).hexdigest()
            rows.append(f"{name},{name}.wav,{self.sha256[name]},{trials}")
        (self.tmp / "songs.csv").write_text("\n".join(rows) + "\n")
        (self.tmp / "prompt.yaml").write_text(PROMPT)
        self.folder = build_experiment("example", self.tmp / "prompt.yaml", self.root, audio_list=self.tmp / "songs.csv",
                                       audio_folder=self.audio, now=NOW)
        self.run_folder = self.folder / "runs" / RUN
        self.openai = FakeOpenAI()
        self.client = OpenAIBatchClient(self.openai)

    def prepare(self, **changes):
        return prepare_run(**{"experiment_id": EXPERIMENT, "model_key": MODEL, "experiments_root": self.root,
                              "client": self.client, "audio_folder": str(self.audio), **changes})

    def send(self) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(send_run(self.prepare(), self.client, self.registry, now=NOW), self.run_folder)
        return output.getvalue()

    def collect(self) -> tuple[list[str], str]:
        with mock.patch.object(collect, "OpenAIBatchClient", return_value=self.client), contextlib.redirect_stderr(io.StringIO()) as messages:
            return collect.run_collect_results(self.registry, self.root, None, "global"), messages.getvalue()

    def info(self) -> dict:
        return json.loads((self.run_folder / "run_info.json").read_text())

    def labels(self) -> dict[str, str]:
        with (self.folder / "results.csv").open(encoding="utf-8", newline="") as handle:
            return {row["request_id"]: row["result"] for row in csv.DictReader(handle)}

    # --- sending --------------------------------------------------------------------

    def test_checking_sends_and_writes_nothing(self) -> None:
        self.assertEqual(len(self.prepare().native_requests), 3)
        self.assertEqual((self.openai.uploads, self.openai.jobs), ([], []))
        self.assertFalse((self.folder / "runs").exists())

    def test_each_song_is_uploaded_once_under_a_name_that_says_nothing(self) -> None:
        self.send()
        two_days = {"anchor": "created_at", "seconds": 172800}
        self.assertEqual(self.openai.uploads, [
            {"id": "file-1", "name": f"{self.sha256['a'][:16]}.wav", "purpose": "user_data", "expires_after": two_days},
            {"id": "file-2", "name": f"{self.sha256['b'][:16]}.wav", "purpose": "user_data", "expires_after": two_days},
            {"id": "file-3", "name": "requests.jsonl", "purpose": "batch", "expires_after": two_days},
        ])
        self.assertEqual(self.openai.contents["file-2"], (self.audio / "b.wav").read_bytes())

    def test_the_job_and_its_record(self) -> None:
        self.assertIn("Uploaded 2 of 2 songs", self.send())
        (job,) = self.openai.jobs
        self.assertEqual(job.asked, {"input_file_id": "file-3", "endpoint": "/v1/responses", "completion_window": "24h",
                                     "metadata": {"run": f"{EXPERIMENT}__{RUN}"}})
        self.assertEqual(job.max_retries, 0)  # the openai package must not ask again by itself
        sent = [json.loads(line) for line in self.openai.contents["file-3"].decode().splitlines()]
        record = [json.loads(line) for line in (self.run_folder / "native_requests.jsonl").read_text().splitlines()]
        self.assertEqual([line["custom_id"] for line in sent], [A1, A2, B1])
        ids = [line["body"]["input"][0]["content"][0].pop("file_id") for line in sent]
        names = [line["body"]["input"][0]["content"][0].pop("file_id") for line in record]
        self.assertEqual(ids, ["file-1", "file-1", "file-2"])
        self.assertEqual(names[2], f"<upload ID of {self.audio.resolve()}/b.wav>")
        self.assertEqual(sent, record)  # the same but for the song's ID
        self.assertEqual(json.loads((self.run_folder / "upload_ids.json").read_text()), {"a.wav": "file-1", "b.wav": "file-2"})
        info = self.info()
        self.assertEqual((info["status"], info["job"]["job_id"], info["job"]["input_uri"]), ("JOB_STATE_PENDING", "batch_1", "file-3"))
        (listed,) = read_registry(self.registry)
        self.assertEqual((listed.job_id, listed.backend, listed.model), ("batch_1", "openai", MODEL))

    def test_when_sending_fails(self) -> None:
        for where, error, status, uploads in (
            ("upload_error", ConnectionError("lost"), "sending failed", 1),
            ("job_error", api_error(400), "sending failed", 3),
            ("job_error", api_error(429), "sending failed", 3),
            ("job_error", api_error(500), "sending failed, but OpenAI may have received it", 3),
            ("job_error", ConnectionError("lost"), "sending failed, but OpenAI may have received it", 3),
            ("job_error", KeyboardInterrupt(), "sending failed, but OpenAI may have received it", 3),
        ):
            with self.subTest(where=where, error=repr(error)):
                self.setUp()
                setattr(self.openai, where, error)
                with self.assertRaises(type(error)), contextlib.redirect_stdout(io.StringIO()) as output:
                    send_run(self.prepare(), self.client, self.registry, now=NOW)
                self.assertEqual((self.info()["status"], len(self.openai.uploads)), (status, uploads))
                self.assertEqual(f"{EXPERIMENT}__{RUN}" in output.getvalue(), "may have" in status)  # what to look for
                self.assertEqual(read_registry(self.registry), [])

    def test_a_song_that_changed_after_the_check_is_not_sent(self) -> None:
        run = self.prepare()
        (self.audio / "b.wav").write_bytes(b"another song")
        with self.assertRaisesRegex(ValueError, "was changed after it was checked"), contextlib.redirect_stdout(io.StringIO()):
            send_run(run, self.client, self.registry, now=NOW)
        self.assertEqual((self.info()["status"], self.openai.jobs), ("sending failed", []))

    def test_what_cannot_be_sent_is_refused_before_uploading(self) -> None:
        for changes, message in (({"audio_folder": "gs://bucket/a"}, "from this computer"), ({"audio_folder": ""}, "--audio-folder is required"),
                                 ({"batch_folder": "gs://bucket/x"}, "only for Gemini")):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, message):
                self.prepare(**changes)
        for limit, message in (("MAX_REQUESTS", "3 requests in a file"), ("MAX_FILE_BYTES", "per job")):
            with self.subTest(limit), mock.patch.object(openai_batch, limit, 2), self.assertRaisesRegex(ValueError, message):
                self.prepare()
        model = run_experiment.load_model(MODEL)
        model.limits["max_file_bytes"] = 100
        with mock.patch.object(run_experiment, "load_model", return_value=model), self.assertRaisesRegex(ValueError, "a.wav: too large to send"):
            self.prepare()
        self.assertEqual(self.openai.uploads, [])

    # --- collecting -----------------------------------------------------------------

    def test_the_answers_are_saved_as_they_came_and_put_in_the_table(self) -> None:
        self.send()
        self.assertIn("Not finished yet", self.collect()[1])
        answers = [answer(B1), answer(A1), answer(A2, "I would say 7.")]  # in another order
        self.openai.finish(answers=answers)
        self.assertEqual(self.collect()[0], [EXPERIMENT])
        self.assertEqual([json.loads(line) for line in (self.run_folder / "raw_output.jsonl").read_text().splitlines()], answers)
        self.assertEqual(self.labels(), {A1: "ok", A2: "unexpected", B1: "ok"})
        info = self.info()
        self.assertEqual((info["status"], info["models_served"]), ("JOB_STATE_SUCCEEDED", [MODEL]))
        self.assertEqual(info["tokens"], {"answers_counted": 3, "input_tokens": 30, "output_tokens": 9, "reasoning_tokens": 3})
        self.assertEqual(self.collect(), ([], ""))  # not collected twice

    def test_failed_requests_come_from_the_second_file(self) -> None:
        for status, answers, failures, labels in (
            ("expired", [answer(A1)], [failure(A2, "batch_expired"), failure(B1, "batch_expired")], ["ok", "missing", "missing"]),
            ("completed", [answer(A1)], [failure(A2, "server_error"), failure(B1, "bio_policy")], ["ok", "error", "refused"]),
            ("completed", [], [failure(name, "server_error") for name in (A1, A2, B1)], ["error"] * 3),
            ("cancelled", [answer(A1)], [], ["ok", "missing", "missing"]),
            ("expired", [], [], ["missing"] * 3),
        ):
            with self.subTest(status=status, labels=labels):
                self.setUp()
                self.send()
                self.openai.finish(status, answers, failures)
                self.collect()
                self.assertEqual(list(self.labels().values()), labels)
                self.assertEqual(read_registry(self.registry)[0].result_collected, "true")

    def test_a_rejected_request_file_counts_as_not_sent(self) -> None:
        self.send()
        self.openai.finish("failed")
        self.openai.jobs[0].errors = SimpleNamespace(data=[SimpleNamespace(code="invalid_json", message="Not JSON.", line=2)])
        collected, messages = self.collect()
        self.assertEqual(collected, [])
        self.assertIn("no song was processed. Reason: invalid_json: Not JSON. (line 2)", messages)
        info = self.info()
        self.assertEqual((info["status"], info["error"]), ("sending failed", "OpenAI rejected the request file: invalid_json: Not JSON. (line 2)"))
        self.assertFalse((self.folder / "results.csv").exists())
        self.assertEqual(self.collect(), ([], ""))  # said once

    # --- the command and the key ----------------------------------------------------

    def test_the_command_sends_only_with_send(self) -> None:
        command = ["cli.py", "run-experiment", "--experiment", EXPERIMENT, "--model", MODEL, "--audio-folder", str(self.audio),
                   "--artifacts-root", str(self.root), "--registry-path", str(self.registry)]
        for extra, message, jobs in (([], "Nothing was sent", 0), (["--send"], "Sent. Run folder:", 1)):
            with mock.patch.object(sys, "argv", command + extra), contextlib.redirect_stdout(io.StringIO()) as output, \
                    mock.patch.object(cli, "OpenAIBatchClient", return_value=self.client):
                cli.main()
            self.assertIn(message, output.getvalue())
            self.assertEqual(len(self.openai.jobs), jobs)

    def test_the_key(self) -> None:
        with mock.patch.object(openai_batch, "load_env_file", return_value={"OPENAI_API_KEY": "from-file"}):
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                self.assertEqual(openai_batch.api_key(), "from-file")
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "two words"}), self.assertRaisesRegex(ValueError, "a space") as caught:
                openai_batch.api_key()
            self.assertNotIn("two words", str(caught.exception))
        with mock.patch.object(openai_batch, "load_env_file", return_value={}), mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}), \
                self.assertRaisesRegex(ValueError, "OPENAI_API_KEY is not set"):
            openai_batch.api_key()


if __name__ == "__main__":
    unittest.main()
