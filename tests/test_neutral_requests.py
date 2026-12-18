"""Tests of the shared request lines: reading the song list, and building requests.jsonl.

The snapshot tests/golden/requests.jsonl holds the same songs and prompts as the
native_*.jsonl snapshots (tests/test_native_requests.py). After an intended change:

    UPDATE_GOLDEN=1 python -m unittest tests.test_neutral_requests
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from neutral_requests import (  # noqa: E402
    Song, build_request_lines, load_audio_list, load_transcriptions, save_request_lines,
)
from prompts import load_prompt_spec  # noqa: E402

GOLDEN = REPO / "tests" / "golden" / "requests.jsonl"

SIMPLE = """prompt_id: golden_simple_v1
kind: simple
prompt_text: |
  Rate how this excerpt makes you feel, from 0 to 100.
  Return JSON with "joy" and "sadness".
response_schema:
  joy: number
  sadness: number
"""
TEMPLATED = """prompt_id: golden_templated_textfirst_v1
kind: templated
audio_position: after
prompt_text: |
  Rate this felt emotion from 0 to 100: {{item}}
variables:
  item:
    - joy
    - sadness
response_schema:
  score: number
"""


def audio_song(file_id: str, extension: str, mime_type: str, trials: int = 1) -> Song:
    """A made-up song; no audio file needed."""
    sha256 = hashlib.sha256(file_id.encode()).hexdigest()
    audio = {"path": f"{file_id}.{extension}", "sha256": sha256, "mime_type": mime_type, "duration_s": 30.0}
    return Song(file_id=file_id, trials=trials, audio=audio)


AUDIO_SONGS = [audio_song("3f9a1c7e5b2d8046", "wav", "audio/wav"), audio_song("8c1d2e3f4a5b6c7d", "mp3", "audio/mpeg")]
TEXT_SONGS = [Song(file_id="5e6f7a8b9c0d1e2f", transcription="Example transcription line.")]


class TempFolderTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def spec(self, text: str):
        path = self.tmp / "prompt.yaml"
        path.write_text(text, encoding="utf-8")
        return load_prompt_spec(path)

    def build(self, songs: list[Song], spec_text: str) -> list[dict[str, Any]]:
        spec = self.spec(spec_text)
        return build_request_lines(songs, spec, experiment_id=f"example__{spec.prompt_id}__20260101T0000", dataset_id="example")


class BuildRequestLinesTest(TempFolderTest):
    def test_requests_file(self) -> None:
        lines = [line for spec in (SIMPLE, TEMPLATED) for songs in (AUDIO_SONGS, TEXT_SONGS) for line in self.build(songs, spec)]
        path = self.tmp / "requests.jsonl"
        save_request_lines(lines, path)
        if os.environ.get("UPDATE_GOLDEN") == "1":
            GOLDEN.write_bytes(path.read_bytes())
        self.assertEqual(path.read_text(encoding="utf-8"), GOLDEN.read_text(encoding="utf-8"))

    def test_one_line_per_song_prompt_and_trial(self) -> None:
        songs = [audio_song("a", "wav", "audio/wav", trials=2), audio_song("b", "wav", "audio/wav")]
        ids = [line["request_id"] for line in self.build(songs, TEMPLATED)]
        prompt = "golden_templated_textfirst_v1__item"
        self.assertEqual(ids, [
            f"a__{prompt}-joy__t1", f"a__{prompt}-joy__t2", f"a__{prompt}-sadness__t1", f"a__{prompt}-sadness__t2",
            f"b__{prompt}-joy__t1", f"b__{prompt}-sadness__t1",
        ])

    def test_music_comes_first_unless_the_prompt_spec_says_after(self) -> None:
        def parts(songs: list[Song], extra: str = "") -> list[dict[str, str]]:
            return self.build(songs, SIMPLE + extra)[0]["parts"]

        self.assertEqual([part["type"] for part in parts(AUDIO_SONGS)], ["audio", "text"])
        self.assertEqual([part["type"] for part in parts(AUDIO_SONGS, "audio_position: after\n")], ["text", "audio"])
        self.assertTrue(parts(TEXT_SONGS)[0]["text"].startswith("Example transcription line.\n\nRate how"))
        self.assertTrue(parts(TEXT_SONGS, "text_position: after\n")[0]["text"].endswith("\n\nExample transcription line."))
        with self.assertRaisesRegex(ValueError, "text_position"):
            parts(TEXT_SONGS, "text_position: middle\n")

    def test_two_requests_never_share_an_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "same ID"):
            self.build(AUDIO_SONGS, TEMPLATED.replace("- joy", "- a b").replace("- sadness", "- a-b"))


class SongListTest(TempFolderTest):
    def setUp(self) -> None:
        super().setUp()
        (self.tmp / "clips").mkdir()
        with wave.open(str(self.tmp / "clips" / "a.wav"), "wb") as handle:  # 1.5 seconds of silence
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(8000)
            handle.writeframes(b"\0\0" * 12000)
        self.sha256 = hashlib.sha256((self.tmp / "clips" / "a.wav").read_bytes()).hexdigest()

    def load(self, text: str, loader=None) -> list[Song]:
        path = self.tmp / "list.csv"
        path.write_text(text, encoding="utf-8")
        return loader(path) if loader else load_audio_list(path, self.tmp)

    def test_audio_list(self) -> None:
        expected = {"path": "clips/a.wav", "sha256": self.sha256, "mime_type": "audio/wav", "duration_s": 1.5}
        self.assertEqual(self.load(f"item_id,audio_path,sha256\nA,clips/a.wav,{self.sha256}\n"), [Song("A", 1, expected)])
        self.assertEqual(self.load(f"item_id,audio_path,sha256,trials\nA,clips/a.wav,{self.sha256},3\n")[0].trials, 3)

    def test_transcriptions(self) -> None:
        songs = self.load("file_id,transcription,trials\nT1,Some words,2\nT2,More words,\n", load_transcriptions)
        self.assertEqual(songs, [Song("T1", 2, transcription="Some words"), Song("T2", 1, transcription="More words")])

    def test_each_mistake_in_the_audio_list_is_refused(self) -> None:
        good, header = f"A,clips/a.wav,{self.sha256}", "item_id,audio_path,sha256"
        mistakes = {
            "missing column": (f"item_id,audio_path\nA,clips/a.wav\n", "sha256"),
            "misspelt trials": (f"{header},trails\n{good},3\n", "trails"),
            "different file": (f"{header}\nA,clips/a.wav,{'0' * 64}\n", "not the file"),
            "file not there": (f"{header}\nA,clips/b.wav,{self.sha256}\n", "not found"),
            "full path": (f"{header}\nA,{self.tmp}/clips/a.wav,{self.sha256}\n", "inside the dataset folder"),
            "bucket path": (f"{header}\nA,gs://bucket/a.wav,{self.sha256}\n", "inside the dataset folder"),
            "outside the folder": (f"{header}\nA,../a.wav,{self.sha256}\n", "inside the dataset folder"),
            "zero trials": (f"{header},trials\n{good},0\n", "trials"),
            "song listed twice": (f"{header}\n{good}\n{good}\n", "listed twice"),
            "empty value": (f"{header}\n,clips/a.wav,{self.sha256}\n", "item_id"),
            "extra value": (f"{header}\n{good},3\n", "number of columns"),
            "no songs": (f"{header}\n", "no songs"),
        }
        for name, (text, expected) in mistakes.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, expected):
                self.load(text)

    def test_a_file_that_is_not_audio_is_refused(self) -> None:
        (self.tmp / "clips" / "a.wav").write_bytes(b"not audio")
        sha256 = hashlib.sha256(b"not audio").hexdigest()
        with self.assertRaisesRegex(ValueError, "as audio"):
            self.load(f"item_id,audio_path,sha256\nA,clips/a.wav,{sha256}\n")


if __name__ == "__main__":
    unittest.main()
