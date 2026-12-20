"""Tests of sending an experiment to Gemini and collecting it (run_experiment.py, `cli.py run-experiment`).

The real VertexBatchClient runs against a fake bucket and a fake Gemini, both in memory.
"""

from __future__ import annotations

import base64
import contextlib
import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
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
import results_table  # noqa: E402
import run_experiment  # noqa: E402
from run_experiment import RunStopped, prepare_retry, prepare_run, send_run  # noqa: E402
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

    def answer(self, folder: Path, count: int = 2, lines: list[tuple[str, dict]] | None = None, job: str = "jobs/1") -> str:
        """Finish the job: Gemini writes its answers to the bucket. lines: request IDs, each with Gemini's candidate."""
        requests = [json.loads(line) for line in (folder / "native_requests.jsonl").read_text().splitlines()]
        text = "".join(json.dumps({"custom_id": request["custom_id"], "response": {
            "candidates": [{"content": {"parts": [{"text": '{"joy": 5}'}]}}], "modelVersion": MODEL}}) + "\n"
            for request in requests[:count])
        if lines is not None:
            text = "".join(json.dumps({"custom_id": name, "response": {"candidates": [candidate]}}) + "\n" for name, candidate in lines)
        sent = self.gemini.jobs[job]
        sent.state.name = "JOB_STATE_SUCCEEDED"
        self.storage.files[f"{sent.dest.gcs_uri.removeprefix('gs://example-bucket/')}/predictions.jsonl"] = text.encode()
        return text

    def table(self) -> list[dict[str, str]]:
        with (self.folder / "results.csv").open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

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
            ({"model_key": "gpt-6.3-astra"}, "reads audio from this computer"),
            ({"audio_folder": ""}, "--audio-folder is required"),
            ({"audio_folder": str(self.audio)}, "must start with gs://"),
            ({"audio_folder": "gs://example-bucket/wrong"}, "missing from the bucket"),
            ({"batch_folder": "/tmp/x"}, "gs://"),
            ({"audio_folder": "gs://example-bucket/example#v2"}, "# or \\?"),
            ({"batch_folder": "gs://example-bucket/x?y"}, "# or \\?"),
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
        self.assertEqual((info["status"], info["error"]), (run_experiment.MAYBE_SENT["vertex"], "ConnectionError: lost"))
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
        self.assertEqual((info["status"], info["results"], info["models_served"]), ("JOB_STATE_SUCCEEDED", {"ok": 2}, [MODEL]))
        self.assertEqual([row["result"] for row in self.table()], ["ok", "ok"])
        self.assertEqual(self.collect()[0], [])  # not collected twice
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(collect.run_rebuild_results(self.registry, self.root), [EXPERIMENT])

    def test_collect_warns_about_missing_answers(self) -> None:
        self.answer(self.send(), count=1)
        self.assertIn("1 ok, 1 missing (b__test_v1__t1)", self.collect()[1])

    def test_collect_records_a_failed_job(self) -> None:
        folder = self.send()
        self.gemini.jobs["jobs/1"].state.name = "JOB_STATE_FAILED"
        self.assertIn("ended with JOB_STATE_FAILED", self.collect()[1])
        self.assertEqual(json.loads((folder / "run_info.json").read_text())["status"], "JOB_STATE_FAILED")
        self.assertEqual([row["result"] for row in self.table()], ["missing", "missing"])

    def test_a_job_that_ended_early_still_gives_its_answers(self) -> None:
        for state in ("JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_EXPIRED", "JOB_STATE_CANCELLED"):
            with self.subTest(state):
                self.setUp()
                folder = self.send()
                text = self.answer(folder, count=1)
                self.gemini.jobs["jobs/1"].state.name = state
                collected, messages = self.collect()
                self.assertEqual(collected, [EXPERIMENT])
                self.assertRegex(messages, f"1 ok, 1 missing.*{state}")
                self.assertEqual((folder / "raw_output.jsonl").read_text(), text)
                info = json.loads((folder / "run_info.json").read_text())
                self.assertEqual((info["status"], info["requests_not_ok"]), (state, {"missing": ["b__test_v1__t1"]}))

    def test_an_expired_job_without_answers_is_reported(self) -> None:
        self.send()
        self.gemini.jobs["jobs/1"].state.name = "JOB_STATE_EXPIRED"
        self.assertIn("ended with JOB_STATE_EXPIRED", self.collect()[1])
        self.assertEqual(self.collect(), ([], ""))  # said once

    def test_collect_says_what_is_not_finished(self) -> None:
        self.send()
        self.assertIn(f"Not finished yet: {EXPERIMENT} (JOB_STATE_PENDING)", self.collect()[1])

    def test_every_answer_without_ratings_is_named(self) -> None:
        a, b = "a__test_v1__t1", "b__test_v1__t1"
        fine = {"content": {"parts": [{"text": '{"joy": 5}'}]}}
        for candidate, label in (
            ({"content": {"parts": [{"text": "[]"}]}}, "empty"), ({"content": {"parts": [{"text": "{}"}]}}, "empty"),
            ({"content": {"parts": [{"text": "Let me listen", "thought": True}]}}, "empty"),
            ({"finishReason": "SAFETY"}, "refused"), (None, "missing"),
        ):
            with self.subTest(label, candidate=candidate):
                self.setUp()
                folder = self.send()
                self.answer(folder, lines=[(b, fine), *([(a, candidate)] if candidate else [])])
                self.assertIn(f"1 ok, 1 {label} ({a})", self.collect()[1])
                info = json.loads((folder / "run_info.json").read_text())
                self.assertEqual((info["results"], info["requests_not_ok"]), ({"ok": 1, label: 1}, {label: [a]}))
                self.assertEqual([row["result"] for row in self.table()], [label, "ok"])

    def test_a_second_answer_to_one_request_is_named(self) -> None:
        a, fine = "a__test_v1__t1", {"content": {"parts": [{"text": '{"joy": 5}'}]}}
        self.answer(self.send(), lines=[(a, fine), (a, fine)])
        self.assertRegex(self.collect()[1], f"(?s)1 ok, 1 missing.*WARNING: answered more than once: {a}")

    def test_a_problem_with_the_table_does_not_lose_the_answers(self) -> None:
        folder = self.send()
        text = self.answer(folder)
        with mock.patch.object(results_table, "save_table", side_effect=OSError("disk full")):
            collected, messages = self.collect()
        self.assertEqual((collected, (folder / "raw_output.jsonl").read_text()), ([EXPERIMENT], text))
        self.assertRegex(messages, "(?s)WARNING: the results table could not be made: OSError: disk full.*make the table with:\n"
                         rf"  python cli.py rebuild-results --experiment {EXPERIMENT} --artifacts-root {self.root.resolve()}")
        self.assertEqual(read_registry(self.registry)[0].result_collected, "true")

    def test_a_gemini_retry_goes_to_the_same_bucket_and_fills_the_table(self) -> None:
        a, b = "a__test_v1__t1", "b__test_v1__t1"
        fine = {"content": {"parts": [{"text": '{"joy": 5}'}]}}
        folder = self.send()
        with self.assertRaisesRegex(ValueError, "Only a run that has ended"):
            prepare_retry(EXPERIMENT, folder.name, self.root, self.client)
        self.answer(folder, lines=[(a, fine), (b, {"finishReason": "SAFETY"})])
        self.collect()
        refused = type("ClientError", (Exception,), {"code": 400})("no permission")
        for hours, problem in ((1, refused), (2, OSError("no connection"))):  # Google said no; the upload failed
            run = prepare_retry(EXPERIMENT, folder.name, self.root, self.client)
            where = mock.patch.object(self.client, "upload_file", side_effect=problem) if problem is not refused else contextlib.nullcontext()
            self.gemini.error = refused
            with where, self.assertRaises(type(problem)), contextlib.redirect_stdout(io.StringIO()):
                send_run(run, self.client, self.registry, project="example-project", location="global", now=NOW + timedelta(hours=hours))
        self.gemini.error = None
        run = prepare_retry(EXPERIMENT, folder.name, self.root, self.client)  # it was never sent, so this is still the first retry
        retry = send_run(run, self.client, self.registry, project="example-project", location="global", now=NOW + timedelta(hours=3))
        first, second = [self.storage.files[f"gemini-batch-runs/{EXPERIMENT}/{name}/native_requests.jsonl"].decode().splitlines()
                         for name in (folder.name, retry.name)]
        self.assertEqual(second, first[1:])
        self.assertEqual([row["result"] for row in self.table()], ["ok", "refused"])
        self.answer(retry, lines=[(b, fine)], job="jobs/2")
        self.assertIn(f"(retry of {folder.name}): 1 ok", self.collect()[1])
        self.assertEqual([(row["result"], row["attempt"], row["first_failure"]) for row in self.table()], [("ok", "1", ""), ("ok", "2", "refused")])
        with self.assertRaisesRegex(ValueError, "already retried"):
            prepare_retry(EXPERIMENT, folder.name, self.root, self.client)

    def test_a_retry_that_google_may_have_received_is_not_sent_again_unless_the_user_looked(self) -> None:
        folder = self.send()
        self.answer(folder, count=1)
        self.collect()
        make_job = self.gemini.create

        def lost(**job) -> None:
            make_job(**job)
            raise ConnectionError("lost")

        def retry(*options: str) -> str:
            command = ["cli.py", "retry-run", "--experiment", EXPERIMENT, "--run", folder.name, "--send", *options,
                       "--artifacts-root", str(self.root), "--registry-path", str(self.registry)]
            with mock.patch.object(sys, "argv", command), mock.patch.object(cli, "VertexBatchClient", return_value=self.client), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                cli.main()
            return output.getvalue()

        self.gemini.batches.create = lost
        with self.assertRaisesRegex(SystemExit, "lost"):
            retry()
        self.gemini.batches.create = make_job
        runs = self.folder / "runs"
        [name] = [path.name for path in runs.iterdir() if path != folder]
        with self.assertRaisesRegex(SystemExit, rf"(?s)Google may have received.*{EXPERIMENT}__{name}\n.*example-project.*--not-received {name}"):
            retry()
        self.assertEqual(len(self.gemini.jobs), 2)  # the first run, and the one retry
        (runs / name).rename(runs / f"{MODEL}__1")  # the next one is in the same minute
        self.gemini.batches.create = lost
        with self.assertRaisesRegex(SystemExit, "lost"):
            retry("--not-received", f"{MODEL}__1")
        self.gemini.batches.create = make_job
        (runs / name).rename(runs / f"{MODEL}__2")
        # Having looked for the first says nothing about the second.
        with self.assertRaisesRegex(SystemExit, f"(?s)Look for\n  {EXPERIMENT}__{MODEL}__2\nin .*--not-received {MODEL}__1 {MODEL}__2"):
            retry("--not-received", f"{MODEL}__1")
        self.assertEqual(len(self.gemini.jobs), 3)
        both = ("--not-received", f"{MODEL}__1", f"{MODEL}__2")
        self.assertIn("Sent.", retry(*both))
        with self.assertRaisesRegex(SystemExit, "already retried"):
            retry(*both)
        self.assertEqual(len(self.gemini.jobs), 4)

    def test_which_errors_prove_that_google_did_not_make_the_job(self) -> None:
        for code, refused in ((400, True), (403, True), (429, True), (408, False), (499, False), (500, False), (503, False), (None, False)):
            with self.subTest(code):
                self.assertEqual(run_experiment.refused_by_vendor(type("APIError", (Exception,), {"code": code})()), refused)

    def test_the_same_retry_in_two_windows_is_sent_once(self) -> None:
        folder = self.send()
        self.answer(folder, count=1)
        self.collect()
        # Both check before either sends, and a new minute starts in between.
        first, second = (prepare_retry(EXPERIMENT, folder.name, self.root, self.client) for _ in range(2))
        make_job = self.gemini.create

        def send(run, minutes: int) -> None:
            send_run(run, self.client, self.registry, project="p", location="global", now=NOW + timedelta(hours=1, minutes=minutes))

        def meanwhile(**job):
            with self.assertRaisesRegex(ValueError, r"already retried, in .* \(sending\)"):  # while the first is being sent
                send(second, 1)
            return make_job(**job)

        self.gemini.batches.create = meanwhile
        send(first, 0)
        with self.assertRaisesRegex(ValueError, "already retried"):  # and afterwards
            send(second, 2)
        self.assertEqual(len(self.gemini.jobs), 2)
        self.assertEqual(len(list((self.folder / "runs").iterdir())), 2)

    def test_a_retry_that_was_killed_while_sending_can_go_on(self) -> None:
        folder = self.send()
        self.answer(folder, count=1)
        self.collect()
        retry = self.folder / "runs" / f"{MODEL}__20260102T0404"
        record, make_job = [], self.gemini.create

        def remember(**job):
            record.append((retry / "run_info.json").read_text())
            return make_job(**job)

        self.gemini.batches.create = remember
        run = prepare_retry(EXPERIMENT, folder.name, self.root, self.client)
        send_run(run, self.client, self.registry, project="p", location="global", now=NOW + timedelta(hours=1))
        (retry / "run_info.json").write_text(record[0])  # as it is when the computer stops at that moment
        with self.assertRaisesRegex(ValueError, f"--not-received {retry.name}"):
            prepare_retry(EXPERIMENT, folder.name, self.root, self.client)
        self.assertEqual(len(prepare_retry(EXPERIMENT, folder.name, self.root, self.client, not_received=[retry.name]).lines), 1)

    def test_an_unusual_line_separator_inside_an_answer_is_kept(self) -> None:
        folder = self.send()
        self.answer(folder)
        name = f"{self.gemini.jobs['jobs/1'].dest.gcs_uri.removeprefix('gs://example-bucket/')}/predictions.jsonl"
        self.storage.files[name] = self.storage.files[name].replace(b"joy", "joy\u2028\u0085".encode())
        self.assertIn("2 incomplete", self.collect()[1])  # read as JSON, with another field name

    def test_one_problem_job_does_not_stop_the_others(self) -> None:
        first = self.send()
        self.answer(first)
        self.folder.rename(self.folder.with_name("renamed"))
        self.folder = build_experiment("example", self.tmp / "prompt.yaml", self.root, audio_list=self.tmp / "songs.csv",
                                       audio_folder=self.audio, now=NOW.replace(minute=5))
        second = send_run(self.prepare(experiment_id=self.folder.name), self.client, self.registry, now=NOW.replace(minute=5))
        self.gemini.jobs["jobs/2"].state.name = "JOB_STATE_SUCCEEDED"
        self.storage.files[f"{self.gemini.jobs['jobs/2'].dest.gcs_uri.removeprefix('gs://example-bucket/')}/p.jsonl"] = b'{"custom_id": "x"}\n'
        collected, messages = self.collect()
        self.assertEqual(collected, [self.folder.name])
        self.assertTrue((second / "raw_output.jsonl").is_file())
        self.assertRegex(messages, f"Could not collect {EXPERIMENT}.*renamed or moved")
        self.assertFalse((self.root / EXPERIMENT).exists())  # no stray folder

    # --- the job list ------------------------------------------------------------

    def test_a_job_list_that_cannot_be_used_stops_before_sending(self) -> None:
        self.registry.parent.mkdir(parents=True)
        for content in ("something,else\n1,2\n", "experiment_id\nx\n"):
            self.registry.write_text(content)
            with self.subTest(content), self.assertRaisesRegex(ValueError, "job list"):
                self.send()
            self.assertEqual(self.gemini.jobs, {})
            self.assertFalse((self.folder / "runs").exists())

    def test_a_job_list_saved_by_excel_still_works(self) -> None:
        self.send()
        self.registry.write_bytes(b"\xef\xbb\xbf" + self.registry.read_bytes())
        send_run(self.prepare(), self.client, self.registry, now=NOW.replace(minute=5))
        self.assertEqual([record.job_id for record in read_registry(self.registry)], ["jobs/1", "jobs/2"])

    def test_a_sent_job_that_cannot_be_listed_is_not_called_unsent(self) -> None:
        with mock.patch.object(run_experiment, "append_registry_record", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(RunStopped, "(?s)WAS sent.*jobs/1.*Do not send it again"):
            self.send()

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
