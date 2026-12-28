"""Snapshot ("golden") tests of what each model actually receives.

tests/golden/requests.jsonl holds the shared request lines (checked by
tests/test_neutral_requests.py). This file runs each formatter on those same lines
and compares the result with the saved native_*.jsonl: what is sent to Gemini (the
batch line), GPT (the batch line), Qwen (the Chat Completions arguments) and Music
Flamingo (the conversation). Audio bytes and upload IDs are only named, so no audio
file is read.

If a change is intentional, regenerate the golden files and review the diff
before committing:

    UPDATE_GOLDEN=1 python -m unittest tests.test_native_requests

All fixtures use placeholder names and random file ids only (public repo).
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from formatters import format_request  # noqa: E402
from model_config import load_model  # noqa: E402

GOLDEN = REPO / "tests" / "golden"
UPDATE = os.environ.get("UPDATE_GOLDEN") == "1"

# snapshot name -> (model, where it reads the audio from)
MODELS = {
    "gemini": ("gemini-4-hydrogen", "gs://example-bucket/audio"),
    "gpt": ("gpt-6.3-astra", "/data/example"),
    "qwen": ("qwen3.5-omni-plus-2026-03-15", "/data/example"),
    "music_flamingo": ("music-flamingo-2601-hf", "/data/example"),
    "qwen_open": ("qwen3-omni-30b-a3b-instruct", "/data/example"),
}


def request_lines() -> list[dict[str, Any]]:
    return [json.loads(line) for line in (GOLDEN / "requests.jsonl").read_text(encoding="utf-8").splitlines()]


def audio_comes_last(line: dict[str, Any]) -> bool:
    return [part["type"] for part in line["parts"]] == ["text", "audio"]


def check_golden(case: unittest.TestCase, name: str, actual: str) -> None:
    path = GOLDEN / name
    if UPDATE:
        path.write_text(actual, encoding="utf-8")
        return
    case.assertTrue(path.exists(), f"Missing golden file {name}; run with UPDATE_GOLDEN=1")
    case.assertEqual(actual, path.read_text(encoding="utf-8"), f"{name} changed")


def jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


class NativeRequestSnapshotTest(unittest.TestCase):
    def test_what_each_model_receives(self) -> None:
        for name, (key, audio_folder) in MODELS.items():
            with self.subTest(model=key):
                model = load_model(key)
                lines = request_lines()
                if model.limits.get("audio_first_only"):  # refused for this model: see FormatterTest
                    lines = [line for line in lines if not audio_comes_last(line)]
                check_golden(self, f"native_{name}.jsonl", jsonl([format_request(line, model, audio_folder) for line in lines]))


class FormatterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.line = request_lines()[0]  # an audio line, audio first

    def test_music_flamingo_refuses_audio_after_the_text(self) -> None:
        late = [line for line in request_lines() if audio_comes_last(line)]
        self.assertEqual(len(late), 4)
        for line in late:
            with self.assertRaisesRegex(ValueError, "audio_position: before"):
                format_request(line, load_model("music-flamingo-2601-hf"), "/data/example")

    def test_both_flamingo_models_are_given_the_same(self) -> None:
        for line in request_lines():
            if not audio_comes_last(line):
                self.assertEqual(*[format_request(line, load_model(key), "/data/example")
                                   for key in ("music-flamingo-2601-hf", "audio-flamingo-next-hf")])

    def test_music_flamingo_refuses_its_own_audio_mark_in_the_text(self) -> None:
        self.line["parts"][1]["text"] = "Rate this <sound>."
        with self.assertRaisesRegex(ValueError, "<sound>"):
            format_request(self.line, load_model("music-flamingo-2601-hf"), "/data/example")

    def test_both_open_models_of_qwen_are_given_the_same_as_flamingo(self) -> None:
        for line in request_lines():
            instruct, thinking = (format_request(line, load_model(f"qwen3-omni-30b-a3b-{name}"), "/data/example")
                                  for name in ("instruct", "thinking"))
            self.assertEqual(instruct, thinking)
            if not audio_comes_last(line):
                self.assertEqual(instruct, format_request(line, load_model("music-flamingo-2601-hf"), "/data/example"))

    def test_open_qwen_refuses_its_own_audio_marks_in_the_text(self) -> None:
        for mark in ("<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"):
            self.line["parts"][1]["text"] = f"Rate this {mark}."
            with self.assertRaisesRegex(ValueError, re.escape(mark)):
                format_request(self.line, load_model("qwen3-omni-30b-a3b-thinking"), "/data/example")

    def test_moss_is_given_the_same_as_flamingo(self) -> None:
        for line in request_lines():
            for name in ("instruct", "thinking"):
                moss = load_model(f"moss-music-8b-{name}")
                with self.subTest(name):
                    if audio_comes_last(line):  # refused, as for the Flamingo models: MOSS always hears the song first
                        with self.assertRaisesRegex(ValueError, "audio_position: before"):
                            format_request(line, moss, "/data/example")
                    else:
                        self.assertEqual(format_request(line, moss, "/data/example"),
                                         format_request(line, load_model("music-flamingo-2601-hf"), "/data/example"))

    def test_moss_refuses_its_own_audio_marks_in_the_text(self) -> None:
        for mark in ("<|audio_bos|>", "<|AUDIO|>", "<|audio_eos|>", "<|system|>", "<|vision_pad|>", "<|user|>"):
            self.line["parts"][1]["text"] = f"Rate this {mark}."
            with self.assertRaisesRegex(ValueError, re.escape(mark)):
                format_request(self.line, load_model("moss-music-8b-thinking"), "/data/example")

    def test_gemini_needs_a_cloud_storage_folder(self) -> None:
        with self.assertRaisesRegex(ValueError, "Cloud Storage"):
            format_request(self.line, load_model("gemini-4-neon"), "/data/example")

    def test_gpt_gets_the_upload_id_when_sending(self) -> None:
        model = load_model("gpt-6.3-astra")
        recorded = format_request(self.line, model, "/data/example")
        sent = format_request(self.line, model, "/data/example", upload_ids={self.line["audio"]["path"]: "file-example"})
        audio = sent["body"]["input"][0]["content"][0]
        self.assertEqual(audio, {"type": "input_audio", "file_id": "file-example"})
        # The record differs from what was sent in the upload ID only.
        audio["file_id"] = recorded["body"]["input"][0]["content"][0]["file_id"]
        self.assertEqual(recorded, sent)

    def test_gpt_never_sends_the_placeholder_for_a_missing_upload(self) -> None:
        with self.assertRaises(KeyError):
            format_request(self.line, load_model("gpt-6.3-astra"), "/data/example", upload_ids={})

    def test_gpt_refuses_audio_types_openai_does_not_accept(self) -> None:
        for mime_type in ("audio/flac", "audio/aac"):
            self.line["audio"]["mime_type"] = mime_type
            with self.assertRaisesRegex(ValueError, mime_type):
                format_request(self.line, load_model("gpt-6.3-astra"), "/data/example")

    def test_gpt_is_sent_our_three_settings_and_nothing_else(self) -> None:
        body = format_request(self.line, load_model("gpt-6.3-astra"), "/data/example")["body"]
        self.assertEqual(set(body), {"model", "input", "reasoning", "store", "prompt_cache_options"})
        # Caching is off only if no part of the message is marked either.
        self.assertEqual(body["prompt_cache_options"], {"mode": "explicit"})
        self.assertNotIn("prompt_cache_breakpoint", json.dumps(body))
        self.assertEqual(body["reasoning"], {"summary": "auto"})  # no effort: OpenAI's default applies

    def test_qwen_gets_the_audio_itself_when_sending(self) -> None:
        model = load_model("qwen3.8-omni-flash")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / self.line["audio"]["path"]).write_bytes(b"sound")
            line = {**self.line, "audio": {**self.line["audio"], "sha256": hashlib.sha256(b"sound").hexdigest()}}
            recorded, sent = (format_request(line, model, tmp, include_audio=flag) for flag in (False, True))
        audio = sent["chat_kwargs"]["messages"][0]["content"][0]["input_audio"]
        self.assertEqual(audio["data"], "data:;base64," + base64.b64encode(b"sound").decode())
        # The record differs from what was sent in the audio bytes only.
        audio["data"] = recorded["chat_kwargs"]["messages"][0]["content"][0]["input_audio"]["data"]
        self.assertEqual(recorded, sent)

    def test_formatting_does_not_change_the_shared_line(self) -> None:
        before = copy.deepcopy(self.line)
        for key, audio_folder in MODELS.values():
            format_request(self.line, load_model(key), audio_folder)
        self.assertEqual(self.line, before)

    def test_unknown_schema_version_or_backend_is_refused(self) -> None:
        model = load_model("gemini-4-neon")
        with self.assertRaisesRegex(ValueError, "backend"):
            format_request(self.line, replace(model, backend="other"), "gs://bucket")
        with self.assertRaisesRegex(ValueError, "schema_version"):
            format_request({**self.line, "schema_version": 2}, model, "gs://bucket")


if __name__ == "__main__":
    unittest.main()
