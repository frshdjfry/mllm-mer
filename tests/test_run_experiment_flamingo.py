"""Tests of running an experiment on a Flamingo model (run_experiment.py, gpu_runner.py, flamingo.py, local_backend.py).

No GPU, no Slurm and no model: each is replaced by a fake.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
import types
import unittest
import wave
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cli  # noqa: E402
import flamingo  # noqa: E402
import gpu_runner  # noqa: E402
import local_backend  # noqa: E402
import results_table  # noqa: E402
from collect import run_collect_results  # noqa: E402
from experiment import build_experiment  # noqa: E402
from local_backend import LocalGpuClient, load_machine_config  # noqa: E402
from model_config import load_model  # noqa: E402
from qwen_api import in_use  # noqa: E402
from registry import read_registry  # noqa: E402
from run_experiment import RunStopped, describe_run, prepare_retry, prepare_run, send_run  # noqa: E402

NOW = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
EXPERIMENT = "example__test_v1__20260102T0304"
MODEL = "music-flamingo-2601-hf"
EXAMPLE_CONFIG = REPO / "config/cambridge-hpc.example.yaml"
PROMPT = "prompt_id: test_v1\nkind: simple\nprompt_text: |\n  Rate joy from 0 to 100.\nresponse_schema:\n  joy: number\n"


def fake_answer(conversation: list[dict]) -> dict:
    """Answers with the name of the audio file it was given."""
    return {"text": json.dumps({"joy": 5, "heard": Path(conversation[0]["content"][0]["path"]).name}), "input_tokens": 9, "output_tokens": 7, "finish_reason": "STOP"}


class GpuRunCase(unittest.TestCase):
    """An experiment with two songs, and stand-ins for Slurm and the model. test_run_experiment_qwen_open.py uses it too."""

    model = MODEL

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp / "outputs/experiments"
        self.registry = self.tmp / "outputs/registry/jobs.csv"
        self.audio = self.tmp / "audio"
        self.audio.mkdir()
        rows = ["item_id,audio_path,sha256"]
        for name in ("a", "b"):
            path = self.audio / f"{name}.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setparams((1, 2, 8000, 0, "NONE", ""))
                handle.writeframes(name.encode() * 16000)
            rows.append(f"{name},{name}.wav,{hashlib.sha256(path.read_bytes()).hexdigest()}")
        (self.tmp / "songs.csv").write_text("\n".join(rows) + "\n")
        (self.tmp / "prompt.yaml").write_text(PROMPT)
        self.experiment = build_experiment("example", self.tmp / "prompt.yaml", self.root, audio_list=self.tmp / "songs.csv",
                                           audio_folder=self.audio, now=NOW)
        self.run_folder = self.experiment / "runs" / f"{self.model}__20260102T0304"
        self.slurm_config = self.tmp / "hpc.yaml"
        self.slurm_config.write_text(EXAMPLE_CONFIG.read_text().replace("<CRSID>", "abc123").replace("<SLURM_ACCOUNT>", "test-account"))
        self.local_config = self.tmp / "here.yaml"
        self.local_config.write_text("launcher: local\nruntime:\n  hf_home: /models\n")

    def prepare(self, **changes):
        inputs = {"experiment_id": EXPERIMENT, "model_key": self.model, "experiments_root": self.root, "audio_folder": str(self.audio)}
        return prepare_run(**{**inputs, **changes})

    def send(self, config: Path, run) -> Path:
        """run stands in for subprocess.run, which would start Slurm or the model."""
        fake = types.SimpleNamespace(run=run, CompletedProcess=subprocess.CompletedProcess, SubprocessError=subprocess.SubprocessError)
        with mock.patch.object(local_backend, "subprocess", fake):
            return send_run(self.prepare(), LocalGpuClient(load_machine_config(config)), self.registry, now=NOW)

    def info(self) -> dict:
        return json.loads((self.run_folder / "run_info.json").read_text())

    def run_model(self, answer=fake_answer) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            gpu_runner.run_folder(self.run_folder, answer=answer)

    def run_here(self, answer):
        """Stands in for starting the runner as its own program."""
        def run(command, cwd, env, pass_fds):
            self.assertEqual(command[1:], ["-m", "gpu_runner", "run-folder", "--run", str(self.run_folder.resolve())])
            self.assertEqual((cwd, env["HF_HOME"]), (REPO, "/models"))
            try:
                self.run_model(answer)
            except RuntimeError:
                return subprocess.CompletedProcess(command, 1)
            return subprocess.CompletedProcess(command, 0)
        return run


class FlamingoRunTest(GpuRunCase):
    # --- as a Slurm job --------------------------------------------------------

    def test_slurm_job_from_submitting_to_collecting(self) -> None:
        sbatch = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="4242;cluster\n"))
        self.assertEqual(self.send(self.slurm_config, sbatch), self.run_folder)
        self.assertEqual(sbatch.call_args.args[0], ["sbatch", "--parsable", str((self.run_folder / "slurm_job.sh").resolve())])
        script = (self.run_folder / "slurm_job.sh").read_text()
        for expected in ("#SBATCH --account test-account", "#SBATCH --gres=gpu:1", "export HF_HOME=/rds/user/abc123/",
                         f"#SBATCH --output={self.run_folder.resolve()}/slurm-%j.out",
                         f"/rds/user/abc123/hpc-work/envs/music-flamingo/bin/python -m gpu_runner run-folder --run {self.run_folder.resolve()}"):
            self.assertIn(expected, script)
        self.assertEqual((self.info()["status"], self.info()["job"]["job_id"]), ("JOB_STATE_PENDING", "slurm:4242"))
        self.assertEqual(self.info()["machine_config"]["slurm"]["partition"], "ampere")

        def collect(state: str) -> list[str]:
            with mock.patch.object(local_backend.LocalGpuClient, "_sacct_state", return_value=state), \
                    mock.patch.object(local_backend.LocalGpuClient, "_sacct", return_value="558|cpu=32,gres/gpu=1\n"), \
                    contextlib.redirect_stderr(io.StringIO()):
                return run_collect_results(self.registry, self.root, None, "global")

        self.assertEqual(collect("JOB_STATE_RUNNING"), [])
        self.run_model()
        self.assertEqual(collect("JOB_STATE_SUCCEEDED"), [EXPERIMENT])
        self.assertEqual((self.info()["status"], self.info()["results"]), ("JOB_STATE_SUCCEEDED", {"ok": 2}))
        self.assertEqual((self.info()["gpu_time"]["gpu_hours"], self.info()["gpu_time"]["seconds"]), (0.155, 558))
        self.assertEqual(self.info()["models_served"], ["nvidia/music-flamingo-2601-hf@6b5be086d52f65a1e204cb0faf70bf54e2741ecd"])

    def test_a_failed_job_still_records_its_gpu_time(self) -> None:
        self.send(self.slurm_config, mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="1\n")))
        with mock.patch.object(local_backend.LocalGpuClient, "_sacct_state", return_value="JOB_STATE_FAILED"), \
                mock.patch.object(local_backend.LocalGpuClient, "_sacct", return_value="3600|gres/gpu=1\n"), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(run_collect_results(self.registry, self.root, None, "global"), [])
        self.assertEqual((self.info()["status"], self.info()["gpu_time"]["gpu_hours"]), ("JOB_STATE_FAILED", 1.0))

    def test_unknown_gpu_hours_do_not_keep_the_answers_from_being_collected(self) -> None:
        self.send(self.slurm_config, mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="1\n")))
        self.run_model()
        with mock.patch.object(local_backend.LocalGpuClient, "_sacct_state", return_value="JOB_STATE_SUCCEEDED"), \
                mock.patch.object(local_backend.LocalGpuClient, "_sacct", return_value=""), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(run_collect_results(self.registry, self.root, None, "global"), [EXPERIMENT])
        self.assertEqual((self.info()["results"], self.info()["gpu_time"]["gpu_hours"]), ({"ok": 2}, None))
        self.assertIn("GPU hours unknown", errors.getvalue())

    def test_the_model_answers_each_request_about_its_own_song(self) -> None:
        self.send(self.slurm_config, mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="1\n")))
        self.run_model()
        lines = [json.loads(line) for line in (self.run_folder / "raw_output.jsonl").read_text().splitlines()]
        heard = {line["custom_id"]: json.loads(line["response"]["candidates"][0]["content"]["parts"][0]["text"])["heard"] for line in lines}
        self.assertEqual(heard, {"a__test_v1__t1": "a.wav", "b__test_v1__t1": "b.wav"})
        machine = json.loads((self.run_folder / "machine_info.json").read_text())
        for field in ("host", "code_version", "started_at", "finished_at"):
            self.assertIn(field, machine)
        self.assertTrue((self.run_folder / "environment.txt").is_file())

    def test_a_run_saved_with_the_old_backend_name_still_works(self) -> None:
        """Until 2026-12-24 the backend was called music-flamingo, and saved records are not changed."""
        self.send(self.slurm_config, mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="1\n")))
        self.run_model(lambda conversation: {"text": "[]", "input_tokens": 9, "output_tokens": 1, "finish_reason": "STOP"})
        for path, new, old in ((self.registry, ",flamingo", ",music-flamingo"),
                               (self.run_folder / "run_info.json", '"backend": "flamingo"', '"backend": "music-flamingo"')):
            self.assertEqual(path.read_text().count(new), 1)
            path.write_text(path.read_text().replace(new, old))
        with mock.patch.object(local_backend.LocalGpuClient, "_sacct_state", return_value="JOB_STATE_SUCCEEDED"), \
                mock.patch.object(local_backend.LocalGpuClient, "_sacct", return_value="3600|gres/gpu=1\n"), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(run_collect_results(self.registry, self.root, None, "global"), [EXPERIMENT])
        self.assertEqual((self.info()["results"], self.info()["gpu_time"]["gpu_hours"]), ({"ok": 0, "empty": 2}, 1.0))
        self.assertEqual(self.info()["model"]["backend"], "music-flamingo")
        run = prepare_retry(EXPERIMENT, self.run_folder.name, self.root)
        self.assertEqual((run.model.backend, len(run.native_requests)), ("flamingo", 2))
        stopped = {"retry_of": self.run_folder.name, "model": {"backend": "music-flamingo"}, "status": "JOB_STATE_FAILED"}
        self.assertTrue(results_table.is_stopped_retry(self.tmp, stopped))

    def test_slurm_refusing_the_job_is_explained(self) -> None:
        refused = subprocess.CalledProcessError(1, "sbatch", stderr="sbatch: error: Invalid account\n")
        with self.assertRaisesRegex(ValueError, "Slurm refused the job: sbatch: error: Invalid account"):
            self.send(self.slurm_config, mock.Mock(side_effect=refused))
        self.assertEqual(self.info()["status"], "sending failed")
        self.assertFalse(self.registry.exists())

    # --- on this computer ------------------------------------------------------

    def test_running_here_needs_no_collecting(self) -> None:
        self.send(self.local_config, self.run_here(lambda conversation: {**fake_answer(conversation), "peak_gpu_memory_gb": 17.3}))
        self.assertEqual((self.info()["status"], self.info()["results"]), ("JOB_STATE_SUCCEEDED", {"ok": 2}))
        self.assertIn("gpu_time", self.info())
        self.assertEqual(json.loads((self.run_folder / "machine_info.json").read_text())["peak_gpu_memory_gb"], 17.3)
        self.assertEqual(read_registry(self.registry)[0].result_collected, "true")

    def test_a_retry_runs_on_the_same_machine_and_warns(self) -> None:
        answers = iter([lambda conversation: {"text": "[]", "input_tokens": 9, "output_tokens": 1, "finish_reason": "STOP"}, fake_answer])
        self.send(self.local_config, self.run_here(lambda conversation: next(answers)(conversation)))
        self.assertEqual(self.info()["results"], {"ok": 1, "empty": 1})
        run = prepare_retry(EXPERIMENT, self.run_folder.name, self.root)
        self.assertIn("will probably answer the same again", describe_run(run))
        self.assertEqual([line["custom_id"] for line in run.native_requests], ["a__test_v1__t1"])
        self.assertEqual(self.info()["machine_config"], load_machine_config(self.local_config))

    def retry(self, number: int, run) -> Path:
        """Send a retry of the first run, with run in place of the model. Returns its folder."""
        first, now = self.experiment / "runs" / f"{MODEL}__20260102T0304", NOW.replace(day=2 + number)
        self.run_folder = first.with_name(f"{MODEL}__{now:%Y%m%dT%H%M}")  # where run_model writes
        fake = types.SimpleNamespace(run=run, CompletedProcess=subprocess.CompletedProcess, SubprocessError=subprocess.SubprocessError)
        with mock.patch.object(local_backend, "subprocess", fake):
            send_run(prepare_retry(EXPERIMENT, first.name, self.root), LocalGpuClient(self.info_of(first)["machine_config"]), self.registry, now=now)
        return self.run_folder

    @staticmethod
    def info_of(folder: Path) -> dict:
        return json.loads((folder / "run_info.json").read_text())

    def rows(self) -> list[tuple[str, ...]]:
        with (self.experiment / "results.csv").open(encoding="utf-8", newline="") as handle:
            return [(row["result"], row["attempt"], row["first_failure"], row["retry_run_id"]) for row in csv.DictReader(handle)]

    def test_a_retry_that_stops_part_way_is_used_and_the_rest_can_be_sent_again(self) -> None:
        def failing(command, cwd, env, pass_fds):
            answers = iter([fake_answer])
            with contextlib.suppress(StopIteration, RuntimeError):
                self.run_model(lambda conversation: next(answers)(conversation))
            return subprocess.CompletedProcess(command, 1)

        def interrupted(command, cwd, env, pass_fds):
            failing(command, cwd, env, pass_fds)
            raise KeyboardInterrupt

        for stops in (failing, interrupted):
            with self.subTest(stops.__name__):
                self.setUp()
                self.send(self.local_config, self.run_here(lambda conversation: {"text": "[]", "input_tokens": 9, "output_tokens": 1, "finish_reason": "STOP"}))
                with self.assertRaisesRegex(RunStopped, "(?s)1 of 2 answers.*retry-run on .*T0304 again"):
                    self.retry(1, stops)
                stopped = self.run_folder
                partial = stopped / "raw_output.jsonl.partial"
                partial.write_text(partial.read_text() + '{"custom_id": "b__te')  # stopped while writing
                self.assertEqual(self.rows(), [("ok", "2", "empty", stopped.name), ("empty", "1", "empty", "")])
                self.assertRegex(results_table.describe_result(stopped), "1 ok. It stopped part-way .*send the 1 requests")
                second = self.retry(2, self.run_here(fake_answer))
                sent = [json.loads(line)["custom_id"] for line in (second / "native_requests.jsonl").read_text().splitlines()]
                self.assertEqual(sent, ["b__test_v1__t1"])  # not the one that was answered
                self.assertEqual(self.rows(), [("ok", "2", "empty", stopped.name), ("ok", "2", "empty", second.name)])
                with self.assertRaisesRegex(ValueError, "already retried"):
                    self.retry(3, self.run_here(fake_answer))

    def test_a_retry_whose_window_was_closed_can_go_on(self) -> None:
        """Nothing is written at that moment, so the run stays at "sending"."""
        for answered in (1, 2):
            with self.subTest(answered):
                self.setUp()
                self.send(self.local_config, self.run_here(lambda conversation: {"text": "[]", "input_tokens": 9, "output_tokens": 1, "finish_reason": "STOP"}))
                first, record = self.run_folder, []

                def closed(command, cwd, env, pass_fds):
                    record.append((self.run_folder / "run_info.json").read_text())
                    with self.assertRaisesRegex(ValueError, r"already retried, in .* \(sending\)"):  # it is still answering
                        prepare_retry(EXPERIMENT, first.name, self.root)
                    answers = iter([fake_answer] * answered)
                    with contextlib.suppress(StopIteration, RuntimeError):
                        self.run_model(lambda conversation: next(answers)(conversation))
                    return subprocess.CompletedProcess(command, 1)

                with self.assertRaises(RunStopped):
                    self.retry(1, closed)
                stopped = self.run_folder
                (stopped / "run_info.json").write_text(record[0])
                self.assertEqual((stopped / "raw_output.jsonl").exists(), answered == 2)
                results_table.build_results_table(self.experiment)
                self.assertEqual([row[0] for row in self.rows()], ["ok", "ok" if answered == 2 else "empty"])
                if answered == 2:
                    with self.assertRaisesRegex(ValueError, "Every request .* already retried"):
                        self.retry(2, self.run_here(fake_answer))
                else:
                    second = self.retry(2, self.run_here(fake_answer))
                    self.assertEqual(self.rows(), [("ok", "2", "empty", stopped.name), ("ok", "2", "empty", second.name)])

    def test_the_run_counts_as_running_while_the_model_program_lives(self) -> None:
        """Also if only our own program is killed. Here a real program, which leaves another one behind."""
        python = self.tmp / "python"
        python.write_text("#!/bin/sh\nsleep 1 >/dev/null 2>&1 &\nexit 1\n")
        python.chmod(0o755)
        client = LocalGpuClient({"launcher": "local", "local": {"python": str(python)}})
        with self.assertRaises(RunStopped):
            send_run(self.prepare(), client, self.registry, now=NOW)
        self.assertTrue(in_use(self.run_folder))
        end = time.monotonic() + 10
        while in_use(self.run_folder) and time.monotonic() < end:
            time.sleep(0.1)
        self.assertFalse(in_use(self.run_folder))

    def test_a_failed_run_says_where_the_reason_is(self) -> None:
        answers = iter([fake_answer, None])

        def second_fails(conversation):
            answer = next(answers)
            if answer is None:
                raise RuntimeError("CUDA out of memory")
            return answer(conversation)

        with self.assertRaisesRegex(RunStopped, "after 1 of 2 answers.*run_failed.txt"):
            self.send(self.local_config, self.run_here(second_fails))
        self.assertIn("CUDA out of memory", (self.run_folder / "run_failed.txt").read_text())
        self.assertFalse((self.run_folder / "raw_output.jsonl").exists())
        self.assertEqual(self.info()["status"], "JOB_STATE_FAILED")

    def test_audio_changed_while_the_job_waited_is_not_used(self) -> None:
        self.send(self.slurm_config, mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="1\n")))
        (self.audio / "b.wav").write_bytes((self.audio / "a.wav").read_bytes())
        answer = mock.Mock(side_effect=fake_answer)
        with self.assertRaisesRegex(ValueError, "b.wav.*changed"):
            self.run_model(answer)
        self.assertEqual(answer.call_count, 1)
        self.assertFalse((self.run_folder / "raw_output.jsonl").exists())

    def test_ctrl_c_is_not_recorded_as_failed_sending(self) -> None:
        def interrupted(command, cwd, env, pass_fds):
            with contextlib.suppress(KeyboardInterrupt):
                self.run_model(mock.Mock(side_effect=[fake_answer([{"content": [{"path": "a.wav"}]}]), KeyboardInterrupt()]))
            raise KeyboardInterrupt

        with self.assertRaisesRegex(RunStopped, "(?s)interrupted.*1 of 2 answers.*start again"):
            self.send(self.local_config, interrupted)
        self.assertEqual(self.info()["status"], "interrupted")

    # --- checks before sending -------------------------------------------------

    def test_machine_config_is_checked(self) -> None:
        for text, message in (
            (EXAMPLE_CONFIG.read_text(), "placeholders"),
            ("launcher: local\nmodel:\n  id: x\n", r"remove \['model'\]"),
            ("slurm: {}\n", "must say launcher"),
            ("launcher: slurm\nslurm:\n  account: a\n", "missing slurm.partition, slurm.time, slurm.python"),
        ):
            path = self.tmp / "bad.yaml"
            path.write_text(text)
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                load_machine_config(path)

    def test_text_only_is_refused(self) -> None:
        (self.tmp / "lyrics.csv").write_text("file_id,transcription\nL1,Some words\n")
        name = build_experiment("lyrics", self.tmp / "prompt.yaml", self.root, transcriptions=self.tmp / "lyrics.csv", now=NOW).name
        with self.assertRaisesRegex(ValueError, "no text-only experiments yet"):
            self.prepare(experiment_id=name, audio_folder="")

    def test_command(self) -> None:
        def run_cli(*arguments: str) -> str:
            output = io.StringIO()
            command = ["cli.py", "run-experiment", "--experiment", EXPERIMENT, "--audio-folder", str(self.audio),
                       "--artifacts-root", str(self.root), "--registry-path", str(self.registry), *arguments]
            with mock.patch.object(sys, "argv", command), contextlib.redirect_stdout(output):
                cli.main()
            return output.getvalue()

        config = ("--machine-config", str(self.slurm_config))
        self.assertIn("Nothing was sent.", run_cli("--model", MODEL, *config))
        self.assertFalse((self.experiment / "runs").exists())
        for arguments, message in ((("--model", MODEL), "--machine-config is required for models on our own GPU"),
                                   (("--model", "qwen3.8-omni-flash", *config), "--machine-config is only for models on our own GPU")):
            with self.subTest(message), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as errors:
                run_cli(*arguments)
            self.assertIn(message, errors.getvalue())

    # --- the model itself, replaced by a fake transformers -----------------------

    def test_the_runner_uses_the_code_of_the_models_family(self) -> None:
        for backend in ("flamingo", "music-flamingo"):  # the second is in records from before 2026-12-24
            with self.subTest(backend), mock.patch.object(flamingo, "load_model", return_value=("answer", {})) as load:
                self.assertEqual(gpu_runner.load_model({"backend": backend, "model_name": "example/model", "revision": "abc"}), ("answer", {}))
                load.assert_called_once_with("example/model", "abc")
        with self.assertRaisesRegex(ValueError, "no code to run .*'vertex'"):
            gpu_runner.load_model({"backend": "vertex", "model_name": "example/model", "revision": ""})

    def test_the_model_is_pinned_and_gets_no_settings_from_us(self) -> None:
        class Tokens:
            """A tiny stand-in for a torch tensor: one row of token numbers."""

            def __init__(self, row): self.row = row
            shape = property(lambda self: (1, len(self.row)))
            def __getitem__(self, key): return Tokens(self.row[key[1]]) if isinstance(key[1], slice) else self.row[key[1]]

        settings = types.SimpleNamespace(
            eos_token_id=9, to_dict=lambda: {"max_new_tokens": 2048, "do_sample": None, "top_k": 5},
            _get_default_generation_params=lambda: {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 50,
                                                    "num_beams": 1, "repetition_penalty": 1.0, "max_length": 20})
        model = mock.MagicMock(device="cuda:0", dtype="bf16", generation_config=settings)
        processor = mock.MagicMock()
        processor.batch_decode.return_value = ["an answer"]

        class Inputs(dict):
            input_ids = Tokens([1, 2])
            to = mock.Mock(side_effect=lambda *args, **kwargs: Inputs(input_ids=Inputs.input_ids))

        processor.apply_chat_template.return_value = Inputs()
        loaders = {name: types.SimpleNamespace(from_pretrained=mock.Mock(return_value=value))
                   for name, value in (("AutoProcessor", processor), ("MusicFlamingoForConditionalGeneration", model))}
        torch = types.SimpleNamespace(__version__="t", version=types.SimpleNamespace(cuda=""),
                                      cuda=types.SimpleNamespace(
                                          is_available=lambda: False, device_count=lambda: 2, max_memory_reserved=lambda gpu: 10e9 + gpu * 1e9))
        for key in ("music-flamingo-2601-hf", "audio-flamingo-next-hf"):
            entry = load_model(key)
            with mock.patch.dict(sys.modules, {"torch": torch, "transformers": types.SimpleNamespace(__version__="t", **loaders)}):
                answer, environment = flamingo.load_model(entry.model_name, entry.revision)
                for end, reason in ((9, "STOP"), (5, "MAX_TOKENS")):
                    model.generate.return_value = Tokens([1, 2, 7, 8, end])
                    self.assertEqual(answer([]), {"text": "an answer", "input_tokens": 2, "output_tokens": 3, "finish_reason": reason,
                                                  "peak_gpu_memory_gb": 21.0})
            for loader in loaders.values():
                self.assertEqual(loader.from_pretrained.call_args.args, (f"nvidia/{key}",))
                self.assertEqual(loader.from_pretrained.call_args.kwargs["revision"], entry.revision)
        self.assertEqual(list(model.generate.call_args.kwargs), ["input_ids"])  # the inputs and nothing else
        Inputs.to.assert_called_with("cuda:0", dtype="bf16")
        self.assertEqual(environment["generation_config"], {"max_new_tokens": 2048, "do_sample": None, "top_k": 5})
        # The model's own top_k, not the one of transformers.
        self.assertEqual(environment["settings_used"], {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 5,
                                                        "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": 2048})
        self.assertEqual(environment["gpu_count"], 2)


if __name__ == "__main__":
    unittest.main()
