"""Snapshot ("golden") tests of what each model actually receives, before the input refactor.

tests/test_formats.py locks the shared requests.jsonl. This file goes one step
further: it saves the native request each backend builds from those lines, i.e.
what is sent to Gemini (the batch line), Qwen (the Chat Completions arguments)
and Music Flamingo (the chat conversation and decoding settings).

Requests are built with the CLI's defaults (temperature 1.0, no seed, no top_p),
so the snapshots show what real runs sent. Each backend gets audio the way real
runs give it: Gemini a gs:// Cloud Storage path, Qwen and Music Flamingo local
file paths. Audio bytes are replaced by a placeholder, so no audio file is read.

The test has two steps: make_request_lines() builds the request lines, and
FORMATTERS turns each line into what one model receives. Both call the current
code; the input refactor (C14) replaces what they call, not the test itself.

If a change is intentional, regenerate the golden files and review the diff
before committing:

    UPDATE_GOLDEN=1 python -m unittest tests.test_native_requests

All fixtures use placeholder names and random file ids only (public repo).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import music_flamingo  # noqa: E402
import qwen_api  # noqa: E402
from prompts import expand_prompt_instances, load_prompt_spec  # noqa: E402
from request_builder import build_gemini_batch_request_json, build_requests  # noqa: E402
from schemas import InputRecord  # noqa: E402

GOLDEN = REPO / "tests" / "golden"
UPDATE = os.environ.get("UPDATE_GOLDEN") == "1"

# Same prompt specs as tests/test_formats.py: audio first (default) and audio after the text.
PROMPT_SPECS = {
    "simple": """prompt_id: golden_simple_v1
kind: simple
prompt_text: |
  Rate how this excerpt makes you feel, from 0 to 100.
  Return JSON with "joy" and "sadness".
response_schema:
  joy: number
  sadness: number
""",
    "templated_textfirst": """prompt_id: golden_templated_textfirst_v1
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
""",
}

# Where each model reads audio from: Gemini (Vertex batch) from Cloud Storage, the others from local files.
AUDIO_FOLDERS = {
    "gemini": "gs://example-bucket/audio",
    "qwen": "/data/example",
    "music_flamingo": "/data/example",
}
AUDIO_FILES = ["3f9a1c7e5b2d8046.wav", "8c1d2e3f4a5b6c7d.mp3"]
TEXT_RECORDS = [InputRecord("text", "5e6f7a8b9c0d1e2f", transcription="Example transcription line.")]


def fake_audio_part(path: str) -> dict[str, Any]:
    """Stands in for qwen_api.audio_part: same shape, no file read, no audio bytes."""
    return {"type": "input_audio", "input_audio": {"data": f"<audio bytes of {path}>", "format": Path(path).suffix[1:]}}


def check_golden(case: unittest.TestCase, name: str, actual: str) -> None:
    path = GOLDEN / name
    if UPDATE:
        path.write_text(actual, encoding="utf-8")
        return
    case.assertTrue(path.exists(), f"Missing golden file {name}; run with UPDATE_GOLDEN=1")
    case.assertEqual(actual, path.read_text(encoding="utf-8"), f"{name} changed")


def jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


# Step 1: build the request lines.

def make_request_lines(audio_folder: str) -> list[dict[str, Any]]:
    """The shared request lines, as `submit-experiment` builds them with the CLI defaults."""
    audio_records = [InputRecord("audio", Path(name).stem, f"{audio_folder}/{name}") for name in AUDIO_FILES]
    lines: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, spec_text in PROMPT_SPECS.items():
            spec_path = Path(tmp) / f"{name}.yaml"
            spec_path.write_text(spec_text)
            instances = expand_prompt_instances(load_prompt_spec(spec_path))
            for source, records in (("audio", audio_records), ("text", TEXT_RECORDS)):
                requests = build_requests(
                    experiment_id=f"example__{name}_{source}__1700000000", dataset_id="example",
                    model="example-model", input_records=records, prompt_instances=instances,
                    trials=1, temperature=1.0, base_seed=None, top_p=None,
                )
                lines += [build_gemini_batch_request_json(request) for request in requests]
    return lines


# Step 2: turn one request line into what that model receives.

def format_gemini(line: dict[str, Any]) -> dict[str, Any]:
    return line  # today's request lines are already in Gemini's batch format


def format_qwen(line: dict[str, Any]) -> dict[str, Any]:
    with mock.patch.object(qwen_api, "audio_part", side_effect=fake_audio_part):
        return {"custom_id": line["custom_id"], "chat_kwargs": qwen_api.request_to_chat_kwargs(line)}


def format_music_flamingo(line: dict[str, Any]) -> dict[str, Any]:
    conversation, temperature, seed, top_p = music_flamingo.request_to_conversation(line)
    return {"custom_id": line["custom_id"], "conversation": conversation,
            "temperature": temperature, "seed": seed, "top_p": top_p}


FORMATTERS = {"gemini": format_gemini, "qwen": format_qwen, "music_flamingo": format_music_flamingo}


class NativeRequestSnapshotTest(unittest.TestCase):
    def test_what_each_model_receives(self) -> None:
        for model, format_request in FORMATTERS.items():
            with self.subTest(model=model):
                lines = make_request_lines(AUDIO_FOLDERS[model])
                check_golden(self, f"native_{model}.jsonl", jsonl([format_request(line) for line in lines]))


if __name__ == "__main__":
    unittest.main()
