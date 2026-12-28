"""Tests of MOSS-Music (moss_music.py). No GPU, no makers' code and no model: each is replaced by a fake.

What is the same for every model on our own GPU is tested in test_run_experiment_flamingo.py.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import gpu_runner  # noqa: E402
import moss_music  # noqa: E402
from model_config import load_model  # noqa: E402

INSTRUCT, THINKING = "moss-music-8b-instruct", "moss-music-8b-thinking"
THINK, END_THINK, END = 151667, 151668, 151645
AUDIO = 151654
# What a new GenerationConfig of transformers 4 holds, which has no _get_default_generation_params.
FILLED_IN = {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 50, "num_beams": 1,
             "repetition_penalty": 1.0, "max_length": 20, "max_new_tokens": None}
CONVERSATION = [{"role": "user", "content": [{"type": "audio", "path": "/songs/a.mp3"}, {"type": "text", "text": "Rate joy."}]}]


class Settings:
    """A stand-in for the GenerationConfig of transformers 4."""

    eos_token_id = END

    def to_dict(self):
        return dict(FILLED_IN)


class MakersCodeTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.git("init", "-q")
        (self.folder / "code.py").write_text("x = 1\n")
        self.git("add", "code.py")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "c")
        self.commit = self.git("rev-parse", "HEAD")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.folder), *args], capture_output=True, text=True, check=True).stdout.strip()

    def check(self, pinned: str) -> Path:
        with mock.patch.object(moss_music, "CODE_COMMIT", pinned), \
                mock.patch.dict(os.environ, {"MOSS_MUSIC_CODE": str(self.folder)}):
            return moss_music.makers_code()

    def test_the_pinned_commit_is_accepted(self) -> None:
        self.assertEqual(self.check(self.commit), self.folder)

    def test_another_commit_stops(self) -> None:
        with self.assertRaisesRegex(ValueError, "is at commit"):
            self.check("0" * 40)

    def test_a_changed_file_stops(self) -> None:
        (self.folder / "code.py").write_text("x = 2\n")
        with self.assertRaisesRegex(ValueError, "changed files"):
            self.check(self.commit)

    def test_the_folder_must_be_named(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "Set MOSS_MUSIC_CODE"):
            moss_music.makers_code()


class ModelTest(unittest.TestCase):
    """The model itself, replaced by fakes of the makers' code."""

    def load(self, key: str):
        processor = mock.MagicMock(audio_token_id=AUDIO)
        processor.config.mel_sr = 16000
        numbers = {"<think>": THINK, "</think>": END_THINK}
        processor.tokenizer.convert_tokens_to_ids.side_effect = lambda names: [numbers[name] for name in names]
        processor.decode.side_effect = lambda tokens, skip_special_tokens: " ".join(
            str(token) for token in tokens if token != END or not skip_special_tokens)

        class Ids(list):
            shape = property(lambda self: (1, len(self)))
            __eq__ = lambda self, number: [token == number for token in self]

        audio = mock.Mock()
        inputs = {"input_ids": Ids([1, AUDIO]), "audio_data": audio}
        processor.return_value.to.return_value = inputs
        model = mock.MagicMock(device="cuda:0", dtype="bf16", generation_config=Settings())
        model.eval.return_value = model
        load_audio = mock.Mock(return_value="the samples")
        loaders = {"MossMusicModel": mock.Mock(from_pretrained=mock.Mock(return_value=model)),
                   "MossMusicProcessor": mock.Mock(from_pretrained=mock.Mock(return_value=processor))}
        cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 1, max_memory_reserved=lambda gpu: 20e9)
        modules = {
            "torch": types.SimpleNamespace(__version__="t", version=types.SimpleNamespace(cuda=""), cuda=cuda),
            "transformers": types.SimpleNamespace(__version__="t"),
            "torchcodec": types.ModuleType("torchcodec"),
            "torchcodec._core": types.SimpleNamespace(get_ffmpeg_library_versions=lambda: {"ffmpeg_version": "7.1.1"}),
            "src": types.ModuleType("src"),
            "src.audio_io": types.SimpleNamespace(load_audio=load_audio),
            "src.modeling_moss_music": types.SimpleNamespace(MossMusicModel=loaders["MossMusicModel"]),
            "src.processing_moss_music": types.SimpleNamespace(MossMusicProcessor=loaders["MossMusicProcessor"]),
        }
        for patch in (mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "path", list(sys.path)),
                      mock.patch.object(moss_music, "makers_code", return_value=Path("/makers"))):
            patch.start()
            self.addCleanup(patch.stop)
        answer, record = gpu_runner.load_model(load_model(key).to_dict())
        return answer, record, types.SimpleNamespace(model=model, processor=processor, inputs=inputs, audio=audio,
                                                     load_audio=load_audio, loaders=loaders)

    def test_each_model_is_pinned_gets_time_markers_and_only_the_answer_length(self) -> None:
        for key, longest in ((INSTRUCT, 1024), (THINKING, 2048)):
            with self.subTest(key):
                answer, record, fakes = self.load(key)
                fakes.model.generate.return_value = [types.SimpleNamespace(tolist=lambda: [1, AUDIO, 7, END])]
                answer(CONVERSATION)
                entry = load_model(key)
                for loader in fakes.loaders.values():
                    self.assertEqual(loader.from_pretrained.call_args.args, (entry.model_name,))
                    self.assertEqual(loader.from_pretrained.call_args.kwargs["revision"], entry.revision)
                self.assertIs(fakes.loaders["MossMusicProcessor"].from_pretrained.call_args.kwargs["enable_time_marker"], True)
                fakes.load_audio.assert_called_with("/songs/a.mp3", sample_rate=16000)
                fakes.processor.assert_called_with(text="Rate joy.", audios=["the samples"])
                fakes.audio.to.assert_called_with("bf16")
                passed = fakes.model.generate.call_args.kwargs
                self.assertEqual(set(passed), {"input_ids", "audio_data", "audio_input_mask", "max_new_tokens"})
                self.assertEqual((passed["max_new_tokens"], passed["audio_input_mask"]), (longest, [False, True]))
                self.assertEqual(record["settings_used"], {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 50,
                                                           "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": longest})
                self.assertEqual((record["moss_music_code"], record["time_markers"], record["ffmpeg"]),
                                 (moss_music.CODE_COMMIT, True, "7.1.1"))

    def test_the_reasoning_is_split_off(self) -> None:
        answer, _, fakes = self.load(THINKING)
        for tokens, reasoning, text, finish_reason in (
            ([THINK, 5, END_THINK, 7, END], [THINK, 5, END_THINK], "7", "STOP"),
            ([THINK, 5, 6], [THINK, 5, 6], "", "MAX_TOKENS"),  # the reasoning never ended
            ([7, END], [], "7", "STOP"),
        ):
            with self.subTest(tokens):
                fakes.model.generate.return_value = [types.SimpleNamespace(tolist=lambda: [1, AUDIO, *tokens])]
                self.assertEqual(answer(CONVERSATION), {
                    "reasoning": " ".join(map(str, reasoning)), "text": text, "finish_reason": finish_reason, "input_tokens": 2,
                    "output_tokens": len(tokens), "reasoning_tokens": len(reasoning), "peak_gpu_memory_gb": 20.0})


if __name__ == "__main__":
    unittest.main()
