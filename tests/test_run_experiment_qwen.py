"""Tests of sending an experiment to Qwen and resuming a stopped run (run_experiment.py, cli.py).

A fake function stands in for Model Studio: no network, no key, nothing paid for.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import wave
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cli  # noqa: E402
import qwen_api  # noqa: E402
import run_experiment  # noqa: E402
from collect import run_collect_results, run_rebuild_results  # noqa: E402
from experiment import build_experiment  # noqa: E402
from registry import read_registry  # noqa: E402
from results_table import describe_result  # noqa: E402
from run_experiment import RunStopped, only_one_at_a_time, prepare_resume, prepare_run, resume_run, send_run  # noqa: E402

NOW = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
EXPERIMENT = "example__test_v1__20260102T0304"
MODEL = "qwen3.8-omni-flash"
RUN = f"{MODEL}__20260102T0304"
PROMPT = "prompt_id: test_v1\nkind: simple\nprompt_text: |\n  Rate joy from 0 to 100.\nresponse_schema:\n  joy: number\n"
REQUESTS = [f"{song}__test_v1__t{trial}" for song in ("a", "b") for trial in (1, 2)]


class Refused(Exception):
    """Qwen's content inspection refuses one song."""

    status_code = 400

    def __init__(self) -> None:
        super().__init__("Error code: 400 - {'code': 'data_inspection_failed', 'message': 'Input data may contain inappropriate content.'}")


class SettingsError(Exception):
    """Also HTTP 400, but without a reason, or about the account."""

    status_code = 400


class FakeQwen:
    """Answers with the checksum of the audio it was given, so a wrong pairing would show."""

    def __init__(self, errors: dict[int, BaseException] | None = None) -> None:
        self.calls: list[dict] = []
        self.errors = errors or {}  # call number -> error

    def __call__(self, kwargs: dict) -> dict:
        self.calls.append(kwargs)
        if len(self.calls) in self.errors:
            raise self.errors[len(self.calls)]
        audio = kwargs["messages"][0]["content"][0]["input_audio"]["data"].removeprefix("data:;base64,")
        heard = hashlib.sha256(base64.b64decode(audio)).hexdigest()
        return {"id": "r", "model": kwargs["model"], "finish_reason": "stop", "text": json.dumps({"joy": 5, "heard": heard}),
                "reasoning": "", "usage": {"total_tokens": 10}}


class QwenRunTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp / "outputs/experiments"
        self.registry = self.tmp / "outputs/registry/jobs.csv"
        self.audio = self.tmp / "audio"
        self.audio.mkdir()
        self.sha = {}
        rows = ["item_id,audio_path,sha256,trials"]
        for name in ("a", "b"):
            path = self.audio / f"{name}.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setparams((1, 2, 8000, 0, "NONE", ""))
                handle.writeframes(name.encode() * 16000)
            self.sha[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(f"{name},{name}.wav,{self.sha[name]},2")
        (self.tmp / "songs.csv").write_text("\n".join(rows) + "\n")
        (self.tmp / "prompt.yaml").write_text(PROMPT)
        self.experiment = build_experiment("example", self.tmp / "prompt.yaml", self.root, audio_list=self.tmp / "songs.csv",
                                           audio_folder=self.audio, now=NOW)
        self.run_folder = self.experiment / "runs" / RUN
        # Never read the real .env: the tests must behave the same on every computer.
        no_env_file = mock.patch.object(qwen_api, "ENV_FILE", self.tmp / "no.env")
        no_env_file.start()
        self.addCleanup(no_env_file.stop)
        self.messages = io.StringIO()
        redirect = contextlib.redirect_stderr(self.messages)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def prepare(self, **changes):
        inputs = {"experiment_id": EXPERIMENT, "model_key": MODEL, "experiments_root": self.root, "audio_folder": str(self.audio)}
        return prepare_run(**{**inputs, **changes})

    def send(self, fake: FakeQwen) -> Path:
        return send_run(self.prepare(), fake, self.registry, now=NOW)

    def stop_after(self, answers: int) -> None:
        with self.assertRaises(RunStopped):
            self.send(FakeQwen({answers + 1: KeyboardInterrupt()}))

    def resume(self, fake: FakeQwen) -> Path:
        return resume_run(prepare_resume(EXPERIMENT, RUN, self.root), fake, self.registry)

    def info(self) -> dict:
        return json.loads((self.run_folder / "run_info.json").read_text())

    def answers(self) -> dict[str, str]:
        """Request ID -> checksum of the audio Qwen heard for it."""
        lines = [json.loads(line) for line in (self.run_folder / "raw_output.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), len({line["custom_id"] for line in lines}))  # no request answered twice
        return {line["custom_id"]: json.loads(line["response"]["candidates"][0]["content"]["parts"][0]["text"])["heard"]
                for line in lines}

    def assert_complete(self) -> None:
        self.assertEqual(self.answers(), {request_id: self.sha[request_id[0]] for request_id in REQUESTS})
        self.assertEqual((self.info()["status"], self.info()["results"]), ("JOB_STATE_SUCCEEDED", {"ok": 4}))
        self.assertTrue((self.experiment / "results.csv").is_file())  # made without a command
        [record] = read_registry(self.registry)
        self.assertEqual((record.status, record.result_collected), ("JOB_STATE_SUCCEEDED", "true"))

    # --- a run that goes well --------------------------------------------------

    def test_a_complete_run(self) -> None:
        fake = FakeQwen()
        self.assertEqual(self.send(fake), self.run_folder)
        self.assert_complete()
        self.assertEqual(self.info()["models_served"], [MODEL])
        [attempt] = self.info()["attempts"]
        for field in ("started_at", "finished_at", "host", "python", "openai_sdk", "base_url", "code_version"):
            self.assertIn(field, attempt)
        self.assertEqual([list(call) for call in fake.calls], [["model", "messages", "modalities", "stream", "stream_options"]] * 4)
        # What was sent is what was recorded, apart from the audio itself.
        recorded = [json.loads(line)["chat_kwargs"] for line in (self.run_folder / "native_requests.jsonl").read_text().splitlines()]
        for call, record in zip(fake.calls, recorded, strict=True):
            call["messages"][0]["content"][0]["input_audio"]["data"] = record["messages"][0]["content"][0]["input_audio"]["data"]
            self.assertEqual(call, record)
        for path in self.run_folder.iterdir():
            self.assertNotIn("base64,", path.read_text(), path.name)
        self.assertEqual(run_collect_results(self.registry, self.root, None, "global"), [])  # nothing left to fetch
        self.assertEqual(run_rebuild_results(self.registry, self.root), [EXPERIMENT])

    def test_checking_sends_and_writes_nothing(self) -> None:
        self.prepare()
        self.assertFalse((self.experiment / "runs").exists())
        self.assertFalse(self.registry.exists())

    def test_problems_stop_the_run_before_sending(self) -> None:
        for changes, message in (
            ({"audio_folder": ""}, "--audio-folder is required"),
            ({"audio_folder": "gs://bucket/example"}, "must be a local folder"),
            ({"audio_folder": str(self.tmp)}, "a.wav: missing"),
            ({"batch_folder": "gs://bucket/x"}, "only for Gemini"),
        ):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, message):
                self.prepare(**changes)
        real = run_experiment.load_model(MODEL)
        with mock.patch.object(run_experiment, "load_model", return_value=replace(real, limits={**real.limits, "max_base64_bytes": 100})):
            with self.assertRaisesRegex(ValueError, "with 2 problems.*\n.*too large to send"):
                self.prepare()
        (self.audio / "a.wav").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "a.wav: not the file in the audio list"):
            self.prepare()

    # --- stopping and resuming -------------------------------------------------

    def test_a_resumed_run_asks_only_for_the_missing_answers(self) -> None:
        self.stop_after(3)
        self.assertEqual(self.info()["status"], "JOB_STATE_STOPPED")
        self.assertFalse((self.run_folder / "raw_output.jsonl").exists())
        self.assertEqual(prepare_resume(EXPERIMENT, RUN, self.root).answered, 3)
        second = FakeQwen()
        self.resume(second)
        self.assertEqual(len(second.calls), 1)
        self.assert_complete()
        attempts = self.info()["attempts"]
        self.assertEqual([attempt["answered_this_attempt"] for attempt in attempts], [3, 1])
        self.assertIn("KeyboardInterrupt", attempts[0]["error"])

    def test_it_can_stop_more_than_once(self) -> None:
        self.stop_after(1)
        with self.assertRaises(RunStopped):
            self.resume(FakeQwen({2: KeyboardInterrupt()}))
        self.resume(FakeQwen())
        self.assert_complete()
        self.assertEqual([attempt["answered_this_attempt"] for attempt in self.info()["attempts"]], [1, 1, 2])

    def test_ctrl_c_keeps_the_answers_and_says_how_to_continue(self) -> None:
        with self.assertRaisesRegex(RunStopped, rf"(?s)Ctrl-C.*2 of 4 answers.*resume-run --experiment {EXPERIMENT} --run {RUN} --send"):
            self.send(FakeQwen({3: KeyboardInterrupt()}))
        self.assertEqual(read_registry(self.registry)[0].status, "JOB_STATE_STOPPED")
        self.assertEqual(run_collect_results(self.registry, self.root, None, "global"), [])
        self.assertIn(f"python cli.py resume-run --experiment {EXPERIMENT}", self.messages.getvalue())

    def test_a_killed_run_can_be_resumed(self) -> None:
        """Killed: the last answer is half written, and nothing was recorded at the end."""
        self.stop_after(2)
        self.registry.unlink()
        info = self.info()
        info["status"] = "running"
        (self.run_folder / "run_info.json").write_text(json.dumps(info))
        partial = self.run_folder / "raw_output.jsonl.partial"
        partial.write_text(partial.read_text() + '{"custom_id": "b__test_v1__t1", "resp')
        self.assertEqual(prepare_resume(EXPERIMENT, RUN, self.root).answered, 2)
        second = FakeQwen()
        self.resume(second)
        self.assertEqual(len(second.calls), 2)
        self.assert_complete()

    def test_resuming_uses_the_settings_the_run_started_with(self) -> None:
        self.stop_after(2)
        changed = replace(run_experiment.load_model(MODEL), model_name="another-model")
        second = FakeQwen()
        with mock.patch.object(run_experiment, "load_model", return_value=changed):
            self.resume(second)
        self.assertEqual({call["model"] for call in second.calls}, {MODEL})

    def test_resuming_refuses_when_the_requests_would_differ(self) -> None:
        self.stop_after(2)

        def newer_code(line, model, audio_folder, include_audio=False):
            native = original(line, model, audio_folder, include_audio)
            native["chat_kwargs"]["temperature"] = 0
            return native

        original = run_experiment.format_request
        with mock.patch.object(run_experiment, "format_request", newer_code):
            with self.assertRaisesRegex(ValueError, "must not mix the two"):
                prepare_resume(EXPERIMENT, RUN, self.root)

    def test_resuming_checks_the_audio_again(self) -> None:
        self.stop_after(2)
        (self.audio / "b.wav").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "b.wav: not the file"):
            prepare_resume(EXPERIMENT, RUN, self.root)

    def test_a_finished_run_is_not_sent_again(self) -> None:
        self.send(FakeQwen())
        with self.assertRaisesRegex(ValueError, "finished"):
            prepare_resume(EXPERIMENT, RUN, self.root)

    def test_a_run_still_going_in_another_window_is_not_sent_twice(self) -> None:
        self.stop_after(2)
        second = FakeQwen()
        with only_one_at_a_time(self.run_folder), self.assertRaisesRegex(ValueError, "still running in another window"):
            self.resume(second)
        self.assertEqual(second.calls, [])
        self.resume(second)  # free again
        self.assert_complete()

    # --- requests that fail ----------------------------------------------------

    def labels(self) -> dict[str, list[str]]:
        return self.info()["requests_not_ok"]

    def many_songs(self, trials: int) -> list[str]:
        """The same experiment, with more requests. Returns their IDs in order."""
        shutil.rmtree(self.experiment)
        table = (self.tmp / "songs.csv").read_text().replace(",2\n", f",{trials}\n")
        (self.tmp / "songs.csv").write_text(table)
        build_experiment("example", self.tmp / "prompt.yaml", self.root, audio_list=self.tmp / "songs.csv", audio_folder=self.audio, now=NOW)
        return [json.loads(line)["request_id"] for line in (self.experiment / "requests.jsonl").read_text().splitlines()]

    def test_one_failed_request_never_stops_the_run(self) -> None:
        for error, label in ((Refused(), "refused"), (SettingsError("Error code: 400"), "refused"), (SettingsError("overdue"), "error"),
                             (RuntimeError("connection dropped"), "error"), (qwen_api.IncompleteAnswer("broke off"), "error")):
            with self.subTest(str(error)):
                self.setUp()
                fake = FakeQwen({2: error})
                self.send(fake)
                self.assertEqual(len(fake.calls), 4)  # not asked again
                self.assertEqual(sorted(self.answers()), [request_id for request_id in REQUESTS if request_id != "a__test_v1__t2"])
                self.assertEqual(self.labels(), {label: ["a__test_v1__t2"]})
                self.assertIn(f"3 ok, 1 {label} (a__test_v1__t2)", describe_result(self.run_folder))
                self.assertIn(f"Failed: {error}", self.messages.getvalue())
                self.assertEqual(read_registry(self.registry)[0].status, "JOB_STATE_SUCCEEDED")

    def test_five_failures_in_a_row_stop_the_run_and_resuming_asks_the_rest(self) -> None:
        requests = self.many_songs(trials=4)  # 8 requests
        fake = FakeQwen({number: SettingsError("overdue") for number in range(2, 9)})
        with self.assertRaisesRegex(RunStopped, "(?s)5 requests in a row failed.*overdue.*1 of 8 answers.*resume-run"):
            self.send(fake)
        self.assertEqual(len(fake.calls), 6)
        self.assertEqual(self.info()["status"], "JOB_STATE_STOPPED")
        self.assertFalse((self.experiment / "results.csv").exists())
        run = prepare_resume(EXPERIMENT, RUN, self.root)
        self.assertRegex(run_experiment.describe_resume(run), r"(?s)Failed: +5.*To send: +2")
        self.resume(FakeQwen())
        self.assertEqual((self.info()["results"], self.labels()), ({"ok": 3, "error": 5}, {"error": requests[1:6]}))

    def test_failures_with_an_answer_in_between_do_not_stop_the_run(self) -> None:
        self.many_songs(trials=5)  # 10 requests
        self.send(FakeQwen({number: SettingsError("Error code: 400") for number in (1, 2, 3, 4, 6, 7, 8, 9)}))
        self.assertEqual(self.info()["results"], {"ok": 2, "refused": 8})

    def test_a_run_whose_last_requests_fail_is_finished(self) -> None:
        self.many_songs(trials=3)  # 6 requests
        self.send(FakeQwen({number: SettingsError("overdue") for number in range(2, 7)}))
        self.assertEqual(self.info()["results"], {"ok": 1, "error": 5})

    def test_a_run_in_which_everything_fails_is_an_error_not_a_refusal(self) -> None:
        self.send(FakeQwen({number: SettingsError("Error code: 400") for number in range(1, 5)}))
        self.assertEqual(self.labels(), {"error": REQUESTS})

    def test_without_any_reply_the_request_is_sent_again_first(self) -> None:
        class RateLimit(Exception):
            status_code = 429

        fake = FakeQwen({2: RateLimit("slow down"), 3: RateLimit("slow down")})
        with mock.patch.object(qwen_api.time, "sleep") as wait:
            self.send(fake)
        self.assertEqual((len(fake.calls), wait.call_count), (6, 2))
        self.assertFalse((self.run_folder / "rejected_requests.jsonl").exists())
        self.assert_complete()

    def test_an_answer_cut_off_before_any_text_is_not_ok(self) -> None:
        class Silent(FakeQwen):
            def __call__(self, kwargs: dict) -> dict:
                return {**super().__call__(kwargs), "text": "", "finish_reason": "length"}

        self.send(Silent())
        self.assertEqual(self.info()["results"], {"ok": 0, "cut_off": 4})

    # --- things that go wrong on this computer -----------------------------------

    def test_the_key_is_never_saved(self) -> None:
        with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": " sk-secret123\n", "QWEN_BASE_URL": "https://example.invalid"}):
            self.assertEqual(qwen_api.api_settings()[0], "sk-secret123")
            self.many_songs(trials=3)
            with self.assertRaises(RunStopped) as stopped:
                self.send(FakeQwen({number: RuntimeError("Illegal header value b'Bearer sk-secret123'") for number in range(1, 6)}))
        self.assertNotIn("sk-secret123", str(stopped.exception))
        self.assertNotIn("sk-secret123", self.messages.getvalue())
        for path in self.run_folder.iterdir():
            self.assertNotIn("sk-secret123", path.read_text(), path.name)
        two_words = {"DASHSCOPE_API_KEY": "sk-one sk-two", "QWEN_BASE_URL": "https://example.invalid"}
        with mock.patch.dict(os.environ, two_words), self.assertRaisesRegex(ValueError, "a space") as refused:
            qwen_api.api_settings()
        self.assertNotIn("sk-one", str(refused.exception))

    def test_a_full_disk_does_not_erase_finished_answers(self) -> None:
        real = Path.write_text

        def disk_full(path: Path, *args, **kwargs):
            if path.name.strip(".").startswith("raw_output.jsonl"):
                path.open("w").close()
                raise OSError("No space left on device")
            return real(path, *args, **kwargs)

        with mock.patch.object(Path, "write_text", disk_full), contextlib.suppress(OSError):
            self.send(FakeQwen())
        self.assertEqual(len(self.answers()), 4)

    def test_audio_changed_during_the_run_is_not_sent(self) -> None:
        class Swaps(FakeQwen):
            def __call__(fake, kwargs: dict) -> dict:
                if len(fake.calls) == 1:
                    (self.audio / "b.wav").write_bytes((self.audio / "a.wav").read_bytes())
                return super().__call__(kwargs)

        fake = Swaps()
        with self.assertRaisesRegex(RunStopped, "(?s)b.wav.*changed.*2 of 4 answers"):
            self.send(fake)
        self.assertEqual(len(fake.calls), 2)

    def test_a_run_in_progress_is_in_the_job_list(self) -> None:
        """So that it can still be found if the window is closed, which records nothing."""
        seen = []

        class Looks(FakeQwen):
            def __call__(fake, kwargs: dict) -> dict:
                seen.append(read_registry(self.registry)[0].status)
                seen.append(run_collect_results(self.registry, self.root, None, "global"))
                return super().__call__(kwargs)

        self.send(Looks())
        self.assertEqual(seen[:2], ["JOB_STATE_RUNNING", []])
        self.assertNotIn("stopped", self.messages.getvalue())
        self.assertIn("JOB_STATE_RUNNING", self.messages.getvalue())
        self.assert_complete()

    def test_collecting_records_that_a_closed_window_stopped_the_run(self) -> None:
        self.stop_after(2)
        (self.run_folder / "run_info.json").write_text(json.dumps({**self.info(), "status": "running"}))
        self.assertEqual(run_collect_results(self.registry, self.root, None, "global"), [])
        self.assertEqual(self.info()["status"], "JOB_STATE_STOPPED")

    # --- the commands ----------------------------------------------------------

    def run_cli(self, fake: FakeQwen, *arguments: str) -> str:
        output = io.StringIO()
        command = ["cli.py", *arguments, "--experiment", EXPERIMENT, "--artifacts-root", str(self.root), "--registry-path", str(self.registry)]
        with mock.patch.object(sys, "argv", command), contextlib.redirect_stdout(output), \
                mock.patch.object(cli, "connect_to_qwen", return_value=fake):
            cli.main()
        return output.getvalue()

    def test_commands(self) -> None:
        run = ("run-experiment", "--model", MODEL, "--audio-folder", str(self.audio))
        fake = FakeQwen({3: KeyboardInterrupt()})
        self.assertIn("Nothing was sent. Add --send to send it.", self.run_cli(fake, *run))
        self.assertEqual(fake.calls, [])
        with self.assertRaisesRegex(SystemExit, "2 of 4 answers are saved"):
            self.run_cli(fake, *run, "--send")
        [folder] = (self.experiment / "runs").iterdir()
        fake = FakeQwen()
        output = self.run_cli(fake, "resume-run", "--run", folder.name)
        self.assertIn("Answered:   2 of 4", output)
        self.assertIn("Nothing was sent.", output)
        self.assertEqual(fake.calls, [])
        self.assertIn("Done.", self.run_cli(fake, "resume-run", "--run", folder.name, "--send"))
        self.assertEqual(len(fake.calls), 2)

    def test_the_resume_command_includes_folders_that_are_not_the_usual_ones(self) -> None:
        with self.assertRaisesRegex(RunStopped, rf"--artifacts-root {self.root.resolve()} --registry-path {self.registry.resolve()}"):
            self.send(FakeQwen({1: KeyboardInterrupt()}))

    def test_a_missing_openai_package_is_explained(self) -> None:
        with mock.patch.object(cli.qwen_api, "api_settings", return_value=("key", "https://example.invalid")), \
                mock.patch.dict(sys.modules, {"openai": None}), self.assertRaisesRegex(ValueError, "pip install 'openai>=1.52'"):
            cli.connect_to_qwen()


if __name__ == "__main__":
    unittest.main()
