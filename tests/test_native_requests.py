"""Snapshot ("golden") tests of what each model actually receives, before the input refactor.

tests/test_formats.py locks the shared requests.jsonl. This file goes one step
further: it saves the native request each backend builds from those lines, i.e.
what is sent to Gemini (the batch line), Qwen (the Chat Completions arguments)
and Music Flamingo (the chat conversation and decoding settings).

Requests are built with the CLI's defaults (temperature 1.0, no seed, no top_p),
so the snapshots show what real runs sent. Each backend gets audio the way real
runs give it: Gemini a gs:// Cloud Storage path, Qwen and Music Flamingo local
file paths. Audio bytes are replaced by a placeholder, so no audio file is read.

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

# Gemini (Vertex batch) reads audio from Cloud Storage; Qwen and Music Flamingo read local files.
GCS_AUDIO_RECORDS = [
    InputRecord("audio", "3f9a1c7e5b2d8046", "gs://example-bucket/audio/3f9a1c7e5b2d8046.wav"),
    InputRecord("audio", "8c1d2e3f4a5b6c7d", "gs://example-bucket/audio/8c1d2e3f4a5b6c7d.mp3"),
]
LOCAL_AUDIO_RECORDS = [
    InputRecord("audio", "3f9a1c7e5b2d8046", "/data/example/3f9a1c7e5b2d8046.wav"),
    InputRecord("audio", "8c1d2e3f4a5b6c7d", "/data/example/8c1d2e3f4a5b6c7d.mp3"),
]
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


class NativeRequestSnapshotTest(unittest.TestCase):
    def batch_lines(self, audio_records: list[InputRecord]) -> list[dict[str, Any]]:
        """The shared request lines, as `submit-experiment` builds them with the CLI defaults."""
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

    def test_gemini_receives(self) -> None:
        check_golden(self, "native_gemini.jsonl", jsonl(self.batch_lines(GCS_AUDIO_RECORDS)))

    def test_qwen_receives(self) -> None:
        with mock.patch.object(qwen_api, "audio_part", side_effect=fake_audio_part):
            rows = [{"custom_id": line["custom_id"], "chat_kwargs": qwen_api.request_to_chat_kwargs(line)}
                    for line in self.batch_lines(LOCAL_AUDIO_RECORDS)]
        check_golden(self, "native_qwen.jsonl", jsonl(rows))

    def test_music_flamingo_receives(self) -> None:
        rows = []
        for line in self.batch_lines(LOCAL_AUDIO_RECORDS):
            conversation, temperature, seed, top_p = music_flamingo.request_to_conversation(line)
            rows.append({"custom_id": line["custom_id"], "conversation": conversation,
                         "temperature": temperature, "seed": seed, "top_p": top_p})
        check_golden(self, "native_music_flamingo.jsonl", jsonl(rows))


if __name__ == "__main__":
    unittest.main()
