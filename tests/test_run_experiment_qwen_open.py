"""Tests of running an experiment on Qwen's open models (qwen_omni.py, and what gpu_runner.py does with their reasoning).

What is the same for every model on our own GPU is tested in test_run_experiment_flamingo.py.
No GPU, no Slurm and no model: each is replaced by a fake.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import cli  # noqa: E402
import gpu_runner  # noqa: E402
import local_backend  # noqa: E402
import results_table  # noqa: E402
from collect import run_collect_results  # noqa: E402
from experiment import build_experiment  # noqa: E402
from model_config import load_model  # noqa: E402
from run_experiment import describe_run, prepare_retry  # noqa: E402
from test_run_experiment_flamingo import EXPERIMENT, NOW, GpuRunCase  # noqa: E402

INSTRUCT = "qwen3-omni-30b-a3b-instruct"
THINKING = "qwen3-omni-30b-a3b-thinking"
THINK, END_THINK, END = 151667, 151668, 151645  # token numbers of <think>, </think> and the end of an answer
# generation_config.json at the pinned revisions, 2026-12-26
FILES = {
    INSTRUCT: {"talker_max_new_tokens": 4096, "talker_repetition_penalty": 1.05, "talker_temperature": 0.9, "talker_top_k": 50, "talker_top_p": 1.0},
    THINKING: {"max_new_tokens": 32768, "repetition_penalty": 1.0, "temperature": 0.6, "top_k": 20, "top_p": 0.95},
}


class ReasoningTest(GpuRunCase):
    """From the model's answer to the results table."""

    model = THINKING

    def rows(self) -> list[dict[str, str]]:
        with (self.experiment / "results.csv").open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_the_reasoning_is_kept_apart_from_the_answer(self) -> None:
        self.send(self.local_config, self.run_here(lambda conversation: {
            "reasoning": '<think>\nPerhaps {"joy": 90}?\n</think>', "text": '\n\n{"joy": 5}',
            "input_tokens": 900, "output_tokens": 50, "reasoning_tokens": 40, "finish_reason": "STOP"}))
        for row in self.rows():
            self.assertEqual((row["result"], row["joy"], row["repairs"]), ("ok", "5", "none"))
            self.assertIn("Perhaps", row["reasoning"])
            self.assertNotIn("Perhaps", row["raw_answer"])
            self.assertEqual((row["input_tokens"], row["output_tokens"], row["reasoning_tokens"]), ("900", "10", "40"))

    def test_reasoning_that_never_ends_is_not_read_as_an_answer(self) -> None:
        self.send(self.local_config, self.run_here(lambda conversation: {
            "reasoning": '<think>{"joy": 90}', "text": "",
            "input_tokens": 900, "output_tokens": 32768, "reasoning_tokens": 32768, "finish_reason": "MAX_TOKENS"}))
        for row in self.rows():
            self.assertEqual((row["result"], row["joy"], row["raw_answer"]), ("cut_off", "", ""))
            self.assertEqual((row["output_tokens"], row["reasoning_tokens"]), ("0", "32768"))
            self.assertIn("joy", row["reasoning"])

    def test_the_retry_warning_is_for_the_model_that_does_not_sample(self) -> None:
        empty = {"reasoning": "", "text": "[]", "input_tokens": 9, "output_tokens": 1, "reasoning_tokens": 0, "finish_reason": "STOP"}
        for model, warned in ((INSTRUCT, True), (THINKING, False)):
            with self.subTest(model):
                self.model = model
                self.setUp()
                self.send(self.local_config, self.run_here(lambda conversation: empty))
                text = describe_run(prepare_retry(EXPERIMENT, self.run_folder.name, self.root))
                self.assertEqual("will probably answer the same again" in text, warned)


class SameAsFlamingoTest(GpuRunCase):
    """What the shared code does for every model on our own GPU, also for this family."""

    model = THINKING

    def test_a_job_records_its_gpu_hours(self) -> None:
        self.send(self.slurm_config, mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="1\n")))
        with mock.patch.object(local_backend.LocalGpuClient, "_sacct_state", return_value="JOB_STATE_FAILED"), \
                mock.patch.object(local_backend.LocalGpuClient, "_sacct", return_value="3600|gres/gpu=1\n"), \
                contextlib.redirect_stderr(io.StringIO()):
            run_collect_results(self.registry, self.root, None, "global")
        self.assertEqual((self.info()["status"], self.info()["gpu_time"]["gpu_hours"]), ("JOB_STATE_FAILED", 1.0))

    def test_a_retry_that_stopped_is_recognised(self) -> None:
        stopped = {"retry_of": "a run", "model": {"backend": "qwen-open"}, "status": "JOB_STATE_FAILED"}
        self.assertTrue(results_table.is_stopped_retry(self.tmp, stopped))

    def test_text_only_is_refused(self) -> None:
        (self.tmp / "lyrics.csv").write_text("file_id,transcription\nL1,Some words\n")
        name = build_experiment("lyrics", self.tmp / "prompt.yaml", self.root, transcriptions=self.tmp / "lyrics.csv", now=NOW).name
        with self.assertRaisesRegex(ValueError, "no text-only experiments yet"):
            self.prepare(experiment_id=name, audio_folder="")

    def test_the_command_needs_a_machine_config(self) -> None:
        command = ["cli.py", "run-experiment", "--experiment", EXPERIMENT, "--audio-folder", str(self.audio), "--model", THINKING,
                   "--artifacts-root", str(self.root), "--registry-path", str(self.registry)]
        with mock.patch.object(sys, "argv", command), self.assertRaises(SystemExit), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            cli.main()
        self.assertIn("--machine-config is required", errors.getvalue())


class ModelTest(unittest.TestCase):
    """The model itself, replaced by a fake transformers."""

    def load(self, key: str):
        """Load a stand-in for the model with its real settings file. Returns answer, the record and the fakes."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        settings_file = Path(folder.name) / "generation_config.json"
        settings_file.write_text(json.dumps(FILES[key]))
        generated = mock.Mock()

        # The two values that generate() has of its own at the pinned commit of transformers.
        def generate(input_ids=None, thinker_max_new_tokens=1024, thinker_eos_token_id=END, **others):
            return generated(input_ids=input_ids, thinker_max_new_tokens=thinker_max_new_tokens, **others)

        defaults = {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 50, "num_beams": 1, "repetition_penalty": 1.0, "max_length": 20}
        config, whole = (types.SimpleNamespace(to_dict=lambda beams=beams: {"max_length": 20, "do_sample": None, "num_beams": beams},
                                               _get_default_generation_params=lambda: defaults)
                         for beams in (None, 9))  # 9: to notice if the settings of the whole model, not the thinker's, are recorded
        model = types.SimpleNamespace(device="cuda:0", dtype="bf16", generation_config=whole, generate=generate,
                                      thinker=types.SimpleNamespace(generation_config=config))

        class Inputs(dict):
            input_ids = types.SimpleNamespace(shape=(1, 2))
            to = mock.Mock(side_effect=lambda *args, **kwargs: Inputs(input_ids="ids"))

        processor = mock.MagicMock()
        processor.apply_chat_template.return_value = Inputs()
        numbers = {"<think>": THINK, "</think>": END_THINK}
        processor.tokenizer.convert_tokens_to_ids.side_effect = lambda names: [numbers[name] for name in names]
        processor.tokenizer.decode.side_effect = lambda tokens, skip_special_tokens: " ".join(
            str(token) for token in tokens if token != END or not skip_special_tokens)
        loaders = {name: types.SimpleNamespace(from_pretrained=mock.Mock(return_value=value))
                   for name, value in (("AutoProcessor", processor), ("Qwen3OmniMoeForConditionalGeneration", model))}
        cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 1, max_memory_reserved=lambda gpu: 70e9)
        modules = {"torch": types.SimpleNamespace(__version__="t", version=types.SimpleNamespace(cuda=""), cuda=cuda),
                   "transformers": types.SimpleNamespace(__version__="t", **loaders),
                   "huggingface_hub": types.SimpleNamespace(hf_hub_download=mock.Mock(return_value=str(settings_file)))}
        patch = mock.patch.dict(sys.modules, modules)
        patch.start()
        self.addCleanup(patch.stop)
        answer, record = gpu_runner.load_model(load_model(key).to_dict())
        return answer, record, types.SimpleNamespace(loaders=loaders, hub=modules["huggingface_hub"], generated=generated,
                                                     processor=processor, inputs=Inputs)

    def test_each_model_is_pinned_and_gets_the_text_settings_of_its_own_file(self) -> None:
        for key, passed, used in (
            (INSTRUCT, {}, {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 50, "max_new_tokens": 1024}),
            (THINKING, {"thinker_repetition_penalty": 1.0, "thinker_temperature": 0.6, "thinker_top_k": 20, "thinker_top_p": 0.95,
                        "thinker_do_sample": True},
             {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 32768}),
        ):
            with self.subTest(key):
                answer, record, fakes = self.load(key)
                fakes.generated.return_value = [types.SimpleNamespace(tolist=lambda: [1, 2, 7, END])]
                answer(["the conversation"])
                asked = fakes.processor.apply_chat_template.call_args
                self.assertEqual(asked.args, ([["the conversation"]],))
                self.assertEqual(asked.kwargs, {"tokenize": True, "add_generation_prompt": True, "return_dict": True, "return_tensors": "pt"})
                self.assertEqual(fakes.generated.call_args.kwargs,
                                 {"input_ids": "ids", "thinker_max_new_tokens": used["max_new_tokens"], **passed})
                self.assertEqual(record["settings_used"], {**used, "num_beams": 1, "repetition_penalty": 1.0})
                entry = load_model(key)
                for loader in fakes.loaders.values():
                    self.assertEqual(loader.from_pretrained.call_args.args, (entry.model_name,))
                    self.assertEqual(loader.from_pretrained.call_args.kwargs["revision"], entry.revision)
                self.assertEqual(fakes.hub.hf_hub_download.call_args.kwargs["revision"], entry.revision)
                loading = fakes.loaders["Qwen3OmniMoeForConditionalGeneration"].from_pretrained.call_args.kwargs
                self.assertEqual((loading["device_map"], loading["dtype"], loading["enable_audio_output"]), ("cuda", "auto", False))
                fakes.inputs.to.assert_called_with("cuda:0", dtype="bf16")

    def test_the_entry_in_models_yaml_says_what_the_settings_file_says(self) -> None:
        documented = load_model(THINKING).documented_defaults
        names = {"max_new_tokens": "max_output_tokens"}  # the one that models.yaml calls something else
        self.assertEqual({name: documented[names.get(name, name)] for name in FILES[THINKING]}, FILES[THINKING])

    def test_the_reasoning_is_split_off(self) -> None:
        answer, _, fakes = self.load(THINKING)
        for tokens, reasoning, text, finish_reason in (
            ([THINK, 5, END_THINK, 7, END], [THINK, 5, END_THINK], "7", "STOP"),
            ([5, END_THINK, 7, END], [5, END_THINK], "7", "STOP"),  # it left out the first mark
            ([THINK, 5, END_THINK, 6, END_THINK, 7, END], [THINK, 5, END_THINK, 6, END_THINK], "7", "STOP"),  # the last mark counts
            ([THINK, 5, 6], [THINK, 5, 6], "", "MAX_TOKENS"),  # the reasoning never ended
            ([THINK, 5, END_THINK, 7], [THINK, 5, END_THINK], "7", "MAX_TOKENS"),
            ([7, END], [], "7", "STOP"),
        ):
            with self.subTest(tokens):
                fakes.generated.return_value = [types.SimpleNamespace(tolist=lambda: [1, 2, *tokens])]
                self.assertEqual(answer([]), {
                    "reasoning": " ".join(map(str, reasoning)), "text": text, "finish_reason": finish_reason, "input_tokens": 2,
                    "output_tokens": len(tokens), "reasoning_tokens": len(reasoning), "peak_gpu_memory_gb": 70.0})


if __name__ == "__main__":
    unittest.main()
