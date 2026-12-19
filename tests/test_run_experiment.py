"""Tests of sending an experiment to Gemini and collecting it (run_experiment.py, `cli.py run-experiment`).

The real VertexBatchClient runs against a fake bucket and a fake Gemini, both in memory.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cli  # noqa: E402
import collect  # noqa: E402
from experiment import build_experiment  # noqa: E402
from model_config import load_model  # noqa: E402
from registry import read_registry  # noqa: E402
from run_experiment import prepare_run, send_run  # noqa: E402
from vertex_batch import VertexBatchClient  # noqa: E402

NOW = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
EXPERIMENT = "example__test_v1__20260102T0304"
MODEL = "gemini-4-neon"
BUCKET_FOLDER = "gs://example-bucket/example"
PROMPT = "prompt_id: test_v1\nkind: simple\nprompt_text: |\n  Rate joy from 0 to 100.\nresponse_schema:\n  joy: number\n"


class FakeBucket:
    """Cloud Storage in memory. The bucket name is ignored: there is only one."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.no_md5: set[str] = set()

    def bucket(self, name: str) -> FakeBucket:
        return self

    def blob(self, name: str) -> SimpleNamespace:
        def upload_from_filename(path: str, content_type: str) -> None:
            self.files[name] = Path(path).read_bytes()

        return SimpleNamespace(
            name=name, upload_from_filename=upload_from_filename, download_as_text=lambda: self.files[name].decode(),
            md5_hash=None if name in self.no_md5 else base64.b64encode(hashlib.md5(self.files.get(name, b"")).digest()).decode(),
        )

    def list_blobs(self, bucket: str, prefix: str) -> list[SimpleNamespace]:
        return [self.blob(name) for name in sorted(self.files) if name.startswith(prefix)]


class FakeGemini:
    """Keeps each batch job it is given."""

    def __init__(self) -> None:
        self.jobs: dict[str, SimpleNamespace] = {}
        self.error: Exception | None = None
        self.batches = SimpleNamespace(create=self.create, get=lambda name: self.jobs[name])

    def create(self, model: str, src: str, config: dict) -> SimpleNamespace:
        if self.error:
            raise self.error
        job = SimpleNamespace(
            name=f"jobs/{len(self.jobs) + 1}", state=SimpleNamespace(name="JOB_STATE_PENDING"), model=model, src=src,
            dest=SimpleNamespace(file_name=None, gcs_uri=f"{src.removesuffix('.jsonl')}/dest"),
        )
        self.jobs[job.name] = job
        return job


class RunExperimentTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp / "outputs/experiments"
        self.registry = self.tmp / "outputs/registry/jobs.csv"
        self.audio = self.tmp / "audio"
        self.audio.mkdir()
        self.storage, self.gemini = FakeBucket(), FakeGemini()
        rows = ["item_id,audio_path,sha256"]
        for name in ("a", "b"):
            content = self.wav(name)
            (self.audio / f"{name}.wav").write_bytes(content)
            self.storage.files[f"example/{name}.wav"] = content
            rows.append(f"{name},{name}.wav,{hashlib.sha256(content).hexdigest()}")
        (self.tmp / "songs.csv").write_text("\n".join(rows) + "\n")
        (self.tmp / "prompt.yaml").write_text(PROMPT)
        self.folder = build_experiment("example", self.tmp / "prompt.yaml", self.root, audio_list=self.tmp / "songs.csv",
                                       audio_folder=self.audio, now=NOW)
        self.client = VertexBatchClient("example-project", "global", storage_client=self.storage, genai_client=self.gemini)

    @staticmethod
    def wav(name: str) -> bytes:
        import wave

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            handle.setparams((1, 2, 8000, 0, "NONE", ""))
            handle.writeframes(name.encode() * 16000)
        return buffer.getvalue()

    def prepare(self, **changes):
        inputs = {"experiment_id": EXPERIMENT, "model_key": MODEL, "experiments_root": self.root, "client": self.client,
                  "audio_folder": BUCKET_FOLDER}
        return prepare_run(**{**inputs, **changes})

    def send(self) -> Path:
        return send_run(self.prepare(), self.client, self.registry, project="example-project", location="global", now=NOW)

    def assert_nothing_sent(self) -> None:
        self.assertEqual(self.gemini.jobs, {})
        self.assertEqual(sorted(self.storage.files), ["example/a.wav", "example/b.wav"])
        self.assertFalse((self.folder / "runs").exists())
        self.assertFalse(self.registry.exists())

    def answer(self, folder: Path, count: int = 2) -> str:
        """Finish the job: Gemini writes its answers to the bucket."""
        requests = [json.loads(line) for line in (folder / "native_requests.jsonl").read_text().splitlines()]
        text = "".join(json.dumps({"custom_id": request["custom_id"], "response": {
            "candidates": [{"content": {"parts": [{"text": '{"joy": 5}'}]}}], "modelVersion": MODEL}}) + "\n"
            for request in requests[:count])
        job = self.gemini.jobs["jobs/1"]
        job.state.name = "JOB_STATE_SUCCEEDED"
        self.storage.files[f"{job.dest.gcs_uri.removeprefix('gs://example-bucket/')}/predictions.jsonl"] = text.encode()
        return text

    def collect(self) -> tuple[list[str], str]:
        messages = io.StringIO()
        with mock.patch.object(collect, "VertexBatchClient", return_value=self.client), contextlib.redirect_stderr(messages):
            return collect.run_collect_results(self.registry, self.root, "example-project", "global"), messages.getvalue()

    # --- checks before sending -------------------------------------------------

    def test_checking_sends_and_writes_nothing(self) -> None:
        run = self.prepare()
        self.assertEqual((len(run.native_requests), run.audio_files_checked), (2, 2))
        self.assert_nothing_sent()

    def test_a_problem_with_the_audio_stops_the_run(self) -> None:
        def change_bucket():
            self.storage.files["example/a.wav"] = b"other"

        def remove_from_bucket():
            del self.storage.files["example/a.wav"]

        def change_local():
            (self.audio / "a.wav").write_bytes(b"other")

        def change_both():
            change_bucket()
            change_local()

        def remove_local():
            (self.audio / "a.wav").unlink()

        def no_md5():
            self.storage.no_md5.add("example/a.wav")

        for damage, message in ((change_bucket, "different file"), (remove_from_bucket, "missing from the bucket"),
                                (change_local, "local file was changed"), (change_both, "local file was changed"),
                                (remove_local, "a.wav: missing from"), (no_md5, "gives no MD5")):
            with self.subTest(damage.__name__):
                self.setUp()
                damage()
                with self.assertRaisesRegex(ValueError, f"(?s)2 audio files in .* with 1 problems.*{message}"):
                    self.prepare()
                self.assertEqual(self.gemini.jobs, {})

    def test_edited_requests_stop_the_run(self) -> None:
        path = self.folder / "requests.jsonl"
        path.write_text(path.read_text().replace("Rate joy", "Rate fear"))
        with self.assertRaisesRegex(ValueError, "changed after it was built"):
            self.prepare()

    def test_wrong_arguments_stop_the_run(self) -> None:
        for changes, message in (
            ({"experiment_id": "other"}, "No experiment"),
            ({"model_key": "gemini-9"}, "Unknown model"),
            ({"audio_folder": ""}, "--audio-folder is required"),
            ({"audio_folder": str(self.audio)}, "must start with gs://"),
            ({"audio_folder": "gs://example-bucket/wrong"}, "missing from the bucket"),
            ({"batch_folder": "/tmp/x"}, "gs://"),
        ):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, message):
                self.prepare(**changes)
        self.assert_nothing_sent()

    def test_building_on_another_computer_is_explained(self) -> None:
        self.audio.rename(self.tmp / "elsewhere")
        with self.assertRaisesRegex(ValueError, "not on this computer"):
            self.prepare()

    def test_text_only_needs_a_batch_folder(self) -> None:
        (self.tmp / "lyrics.csv").write_text("file_id,transcription\nL1,Some words\n")
        name = build_experiment("lyrics", self.tmp / "prompt.yaml", self.root, transcriptions=self.tmp / "lyrics.csv", now=NOW).name
        with self.assertRaisesRegex(ValueError, "--batch-folder is required"):
            self.prepare(experiment_id=name, audio_folder="")
        run = self.prepare(experiment_id=name, audio_folder="", batch_folder="gs://example-bucket/text")
        self.assertEqual((run.audio_files_checked, run.batch_folder), (0, "gs://example-bucket/text"))

    # --- sending ---------------------------------------------------------------

    def test_sending_records_exactly_what_was_sent(self) -> None:
        folder = self.send()
        self.assertEqual(folder, self.folder / f"runs/{MODEL}__20260102T0304")
        remote = f"gemini-batch-runs/{EXPERIMENT}/{folder.name}/native_requests.jsonl"
        self.assertEqual(self.storage.files[remote], (folder / "native_requests.jsonl").read_bytes())
        job = self.gemini.jobs["jobs/1"]
        self.assertEqual((job.model, job.src), (f"publishers/google/models/{MODEL}", f"gs://example-bucket/{remote}"))

        info = json.loads((folder / "run_info.json").read_text())
        self.assertEqual((info["status"], info["requests"], info["audio_folder"]), ("JOB_STATE_PENDING", 2, BUCKET_FOLDER))
        self.assertEqual((info["model"]["key"], info["model"]["settings_sent"]), (MODEL, {"include_thoughts": True}))
        self.assertEqual(info["job"]["job_id"], "jobs/1")
        self.assertEqual(info["job"]["output_uri"], job.dest.gcs_uri)
        for name, path in (("requests.jsonl", self.folder), ("native_requests.jsonl", folder)):
            self.assertEqual(info["sha256"][name], hashlib.sha256((path / name).read_bytes()).hexdigest())
        [record] = read_registry(self.registry)
        self.assertEqual((record.experiment_id, record.job_id, record.model, record.trials, record.temperature),
                         (EXPERIMENT, "jobs/1", MODEL, "1", ""))

    def test_a_run_is_never_overwritten_and_earlier_runs_are_shown(self) -> None:
        folder = self.send()
        self.assertEqual(self.prepare().earlier_runs, [folder.name])
        with self.assertRaisesRegex(ValueError, "never overwritten"):
            self.send()
        self.assertEqual(len(self.gemini.jobs), 1)

    def test_failed_sending_leaves_a_record(self) -> None:
        self.gemini.error = ConnectionError("lost")
        with self.assertRaises(ConnectionError), contextlib.redirect_stdout(io.StringIO()) as output:
            self.send()
        info = json.loads((self.folder / f"runs/{MODEL}__20260102T0304/run_info.json").read_text())
        self.assertEqual((info["status"], info["error"]), ("sending failed", "ConnectionError: lost"))
        self.assertIn("before sending again", output.getvalue())
        self.assertFalse(self.registry.exists())

    # --- collecting ------------------------------------------------------------

    def test_collect_saves_the_raw_answers_in_the_run_folder(self) -> None:
        folder = self.send()
        self.assertEqual(self.collect()[0], [])  # still running
        text = self.answer(folder)
        self.assertEqual(self.collect()[0], [EXPERIMENT])
        self.assertEqual((folder / "raw_output.jsonl").read_text(), text)
        info = json.loads((folder / "run_info.json").read_text())
        self.assertEqual((info["status"], info["requests_answered"], info["models_served"]), ("JOB_STATE_SUCCEEDED", 2, [MODEL]))
        self.assertFalse((self.folder / "results").exists())
        self.assertEqual(self.collect()[0], [])  # not collected twice
        self.assertEqual(collect.run_rebuild_results(self.registry, self.root), [])

    def test_collect_warns_about_missing_answers(self) -> None:
        self.answer(self.send(), count=1)
        self.assertIn("1 of 2 requests answered. WARNING: 1 without an answer", self.collect()[1])

    def test_collect_records_a_failed_job(self) -> None:
        folder = self.send()
        self.gemini.jobs["jobs/1"].state.name = "JOB_STATE_FAILED"
        self.assertIn("ended with JOB_STATE_FAILED", self.collect()[1])
        self.assertEqual(json.loads((folder / "run_info.json").read_text())["status"], "JOB_STATE_FAILED")

    # --- the command -----------------------------------------------------------

    def run_cli(self, *arguments: str) -> str:
        output = io.StringIO()
        command = ["cli.py", "run-experiment", "--experiment", EXPERIMENT, "--model", MODEL, "--project", "example-project",
                   "--artifacts-root", str(self.root), "--registry-path", str(self.registry), *arguments]
        with mock.patch.object(sys, "argv", command), contextlib.redirect_stdout(output), \
                mock.patch.object(cli, "VertexBatchClient", return_value=self.client):
            cli.main()
        return output.getvalue()

    def test_command_says_when_a_model_is_untested(self) -> None:
        for tested in (True, False):
            with mock.patch("run_experiment.load_model", return_value=replace(load_model(MODEL), tested=tested)):
                output = self.run_cli("--audio-folder", BUCKET_FOLDER)
            self.assertEqual("not been tested yet" in output, not tested)
        self.assert_nothing_sent()

    def test_command_sends_only_with_send(self) -> None:
        output = self.run_cli("--audio-folder", BUCKET_FOLDER)
        self.assertIn("Nothing was sent. Add --send to send it.", output)
        self.assertIn("2 files in gs://example-bucket/example, every file matches its checksum", output)
        self.assert_nothing_sent()
        self.assertIn("Sent. Run folder:", self.run_cli("--audio-folder", BUCKET_FOLDER, "--send"))
        self.assertEqual(len(self.gemini.jobs), 1)
        with self.assertRaisesRegex(SystemExit, "Stopped: --audio-folder is required"):
            self.run_cli("--send")


if __name__ == "__main__":
    unittest.main()
