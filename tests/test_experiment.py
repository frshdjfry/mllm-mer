"""Tests of building an experiment folder (experiment.py and `cli.py build-requests`)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
import wave
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cli  # noqa: E402
from experiment import build_experiment, describe_experiment  # noqa: E402

NOW = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
PROMPT = """prompt_id: test_v1
kind: templated
prompt_text: |
  Rate this felt emotion from 0 to 100: {{item}}
variables:
  item:
    - joy
    - sadness
response_schema:
  score: number
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ExperimentTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp / "experiments"
        self.audio = self.tmp / "audio"
        self.audio.mkdir()
        rows = ["item_id,audio_path,sha256,trials"]
        for name, seconds, trials in (("a", 1, 3), ("b", 2, 1)):
            path = self.audio / f"{name}.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"\0\0" * 8000 * seconds)
            rows.append(f"{name},{name}.wav,{sha256(path)},{trials}")
        self.audio_list = self.tmp / "songs.csv"
        self.audio_list.write_text("\n".join(rows) + "\n")
        self.prompt = self.tmp / "prompt.yaml"
        self.prompt.write_text(PROMPT)

    def build(self, **changes) -> Path:
        inputs = {
            "dataset_id": "example", "prompt_spec_path": self.prompt, "experiments_root": self.root,
            "audio_list": self.audio_list, "audio_folder": self.audio, "now": NOW,
        }
        return build_experiment(**{**inputs, **changes})

    def test_experiment_folder(self) -> None:
        folder = self.build()
        self.assertEqual(folder.name, "example__test_v1__20260102T0304")
        self.assertEqual(sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()),
                         ["experiment.json", "inputs/audio_list.csv", "inputs/prompt_spec.yaml", "requests.jsonl"])
        self.assertEqual((folder / "inputs/audio_list.csv").read_bytes(), self.audio_list.read_bytes())
        self.assertEqual((folder / "inputs/prompt_spec.yaml").read_bytes(), self.prompt.read_bytes())

        record = json.loads((folder / "experiment.json").read_text())
        self.assertEqual(record["counts"], {"songs": 2, "prompts": 2, "requests": 8, "songs_by_trials": {"1": 1, "3": 1}})
        self.assertEqual(record["audio_seconds"], 3.0)
        self.assertEqual(record["audio_folder"], str(self.audio.resolve()))
        self.assertIn("commit", record["code_version"])
        for name, checksum in record["sha256"].items():
            self.assertEqual(checksum, sha256(folder / name), name)
        self.assertEqual(len((folder / "requests.jsonl").read_text().splitlines()), 8)

    def test_requests_can_be_rebuilt_exactly_from_the_saved_inputs(self) -> None:
        folder = self.build()
        again = self.build(experiments_root=self.tmp / "again", prompt_spec_path=folder / "inputs/prompt_spec.yaml",
                           audio_list=folder / "inputs/audio_list.csv")
        self.assertEqual((again / "requests.jsonl").read_bytes(), (folder / "requests.jsonl").read_bytes())

    def test_no_computer_specific_path_in_the_requests(self) -> None:
        self.assertNotIn(str(self.tmp), (self.build() / "requests.jsonl").read_text())

    def test_text_only_experiment(self) -> None:
        transcriptions = self.tmp / "lyrics.csv"
        transcriptions.write_text("file_id,transcription\nL1,Some words\n")
        folder = self.build(audio_list=None, audio_folder=None, transcriptions=transcriptions)
        record = json.loads((folder / "experiment.json").read_text())
        self.assertEqual((record["source_type"], record["audio_folder"], record["audio_seconds"]), ("text", None, None))
        self.assertTrue((folder / "inputs/transcriptions.csv").is_file())
        self.assertIn("Some words", describe_experiment(folder))

    def test_an_experiment_is_never_overwritten(self) -> None:
        before = (self.build() / "experiment.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "never overwritten"):
            self.build()
        self.assertEqual((self.root / "example__test_v1__20260102T0304/experiment.json").read_bytes(), before)

    def test_mistakes_leave_nothing_behind(self) -> None:
        mistakes = {
            "space in dataset name": {"dataset_id": "my data"},
            "slash in dataset name": {"dataset_id": "../other"},
            "both kinds of song list": {"transcriptions": self.audio_list},
            "no song list": {"audio_list": None, "audio_folder": None},
            "no audio folder": {"audio_folder": None},
            "wrong audio folder": {"audio_folder": self.tmp},
        }
        for name, changes in mistakes.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.build(**changes)
        self.assertFalse(self.root.exists())

    def run_cli(self, *arguments: str) -> str:
        output = io.StringIO()
        with mock.patch.object(sys, "argv", ["cli.py", "build-requests", *arguments]), contextlib.redirect_stdout(output):
            cli.main()
        return output.getvalue()

    def test_command(self) -> None:
        common = ["--dataset", "example", "--prompt-spec", str(self.prompt), "--artifacts-root", str(self.root)]
        output = self.run_cli(*common, "--audio-list", str(self.audio_list), "--audio-folder", str(self.audio))
        self.assertIn("Requests:   8 per model (2 songs, 2 prompts, trials: 1 for 1 of the songs, 3 for 1 of the songs)", output)
        self.assertIn("[audio: a.wav]\nRate this felt emotion from 0 to 100: joy", output)
        self.assertIn("Nothing was sent.", output)
        with self.assertRaisesRegex(SystemExit, "Nothing was built"):
            self.run_cli(*common)


if __name__ == "__main__":
    unittest.main()
