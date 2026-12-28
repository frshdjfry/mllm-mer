"""A clip longer than the model accepts stops the run before anything is sent (run_experiment.py)."""

from __future__ import annotations

import hashlib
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

import run_experiment  # noqa: E402
from experiment import build_experiment  # noqa: E402
from model_config import load_model, load_models  # noqa: E402
from run_experiment import check_lengths, describe_run, prepare_run  # noqa: E402

NOW = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
PROMPT = "prompt_id: test_v1\nkind: simple\nprompt_text: Rate joy from 0 to 100.\nresponse_schema:\n  joy: number\n"


def lines(**seconds: float) -> list[dict]:
    return [{"audio": {"path": f"{name}.wav", "duration_s": length}} for name, length in seconds.items()]


class ClipLengthTest(unittest.TestCase):
    def test_every_model_uses_its_own_limit(self) -> None:
        for key, model in load_models().items():
            limit = model.limits["max_audio_seconds"]
            with self.subTest(key):
                check_lengths(lines(a=30, b=limit), model)  # exactly at the limit is fine
                with self.assertRaisesRegex(ValueError, rf"1 of 2 clips are longer than {key} accepts \({limit} s\):\n  b.wav"):
                    check_lengths(lines(a=30, b=limit + 0.001), model)

    def test_who_refuses_a_song_of_twenty_one_minutes(self) -> None:
        song = lines(a=21 * 60)
        for key, model in load_models().items():
            if key in ("music-flamingo-2601-hf", "gpt-6.3-astra", "moss-music-8b-instruct", "moss-music-8b-thinking"):
                with self.assertRaises(ValueError):
                    check_lengths(song, model)
            else:
                check_lengths(song, model)

    def test_audio_flamingo_next_takes_thirty_minutes(self) -> None:
        model = load_models()["audio-flamingo-next-hf"]
        check_lengths(lines(a=30 * 60), model)
        with self.assertRaises(ValueError):
            check_lengths(lines(a=30 * 60 + 1), model)

    def test_a_clip_used_by_many_requests_is_named_once(self) -> None:
        with self.assertRaisesRegex(ValueError, "^1 of 1 clips") as caught:
            check_lengths(lines(a=5000) * 3, load_model("music-flamingo-2601-hf"))
        self.assertEqual(str(caught.exception).count("a.wav"), 1)

    def test_text_only_requests_have_no_length(self) -> None:
        check_lengths([{"audio": None}], load_model("gemini-4-neon"))

    def test_a_real_file_stops_the_run_or_is_shown(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            path = tmp / "a.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setparams((1, 2, 8000, 0, "NONE", ""))
                handle.writeframes(b"\0\0" * 8000 * 3)
            (tmp / "songs.csv").write_text(f"item_id,audio_path,sha256\na,a.wav,{hashlib.sha256(path.read_bytes()).hexdigest()}\n")
            (tmp / "prompt.yaml").write_text(PROMPT)
            name = build_experiment("example", tmp / "prompt.yaml", tmp / "out", audio_list=tmp / "songs.csv", audio_folder=tmp, now=NOW).name
            qwen = load_model("qwen3.8-omni-flash")
            run = prepare_run(name, qwen.key, tmp / "out", audio_folder=str(tmp))
            self.assertIn("Longest:    3 s; this model accepts up to 10800 s", describe_run(run))
            with mock.patch.object(run_experiment, "load_model", return_value=replace(qwen, limits={"max_audio_seconds": 2})):
                with self.assertRaisesRegex(ValueError, "a.wav: 3 s"):
                    prepare_run(name, qwen.key, tmp / "out", audio_folder=str(tmp))


if __name__ == "__main__":
    unittest.main()
