from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# The columns of results.csv, in order (docs/results-table.md). The prompt's variables come after
# REQUEST_COLUMNS, and the fields of its response_schema after ANSWER_COLUMNS.
REQUEST_COLUMNS = ["experiment_id", "run_id", "request_id", "dataset_id", "file_id", "audio_path", "audio_sha256",
                   "prompt_id", "prompt_instance_id", "prompt_text_sha256", "trial"]
RUN_COLUMNS = ["model", "model_served", "thinking", "submitted_at"]
ANSWER_COLUMNS = ["result", "repairs", "note", "attempt", "first_failure", "retry_run_id", "finish_reason",
                  "input_tokens", "output_tokens", "reasoning_tokens"]
LAST_COLUMNS = ["extra_fields", "raw_answer", "reasoning"]
# The types a field in the response_schema can have (checked in prompts.py and answers.py).
FIELD_TYPES = ("number", "integer", "string", "boolean")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PromptSpec:
    prompt_id: str
    kind: str
    prompt_text: str
    response_schema: dict[str, Any]
    variables: dict[str, list[str]] = field(default_factory=dict)
    audio_position: str = "before"
    text_position: str = "before"


@dataclass
class PromptInstance:
    prompt_id: str
    prompt_instance_id: str
    prompt_text: str
    response_schema: dict[str, Any]
    variables: dict[str, str]
    audio_position: str = "before"


@dataclass
class RequestMetadataRow:
    """A row of request_metadata.csv, in experiments from before run-experiment (2026-12-18)."""

    request_id: str
    experiment_id: str
    dataset_id: str
    file_id: str
    file_uri: str
    model: str
    prompt_id: str
    prompt_instance_id: str
    trial_index: int
    variable_name: str
    variable_value: str
    temperature: str = ""
    seed: str = ""
    prompt_text_hash: str = ""
    top_p: str = ""


@dataclass
class BatchJobRecord:
    experiment_id: str
    job_id: str
    submitted_at: str
    status: str
    input_jsonl_uri: str
    output_uri_prefix: str
    result_collected: str
    dataset_id: str
    model: str
    prompt_id: str
    trials: int | str
    temperature: str = ""  # this and base_seed: only in jobs from before run-experiment
    base_seed: str = ""
    backend: str = "vertex"


@dataclass
class BatchJobSubmission:
    job_id: str
    status: str
    submitted_at: str
    input_jsonl_uri: str
    output_uri_prefix: str


def write_whole(path: Path, text: str) -> None:
    """Write beside the file and swap it in when complete, so a stop or a full disk never leaves half a file."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
