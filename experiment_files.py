"""The files in an experiment folder: their names, and reading and writing them safely.

    outputs/experiments/<experiment>/
        experiment.json, requests.jsonl      made by build-requests, never changed afterwards
        results.csv                          made by results_table.py
        runs/<run>/                          one folder per model run
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from provenance import sha256_file
from schemas import write_whole

DEFAULT_ARTIFACTS_ROOT = Path("outputs/experiments")

RESULTS = "results.csv"
# In a run folder:
RUN_INFO = "run_info.json"
NATIVE_REQUESTS = "native_requests.jsonl"
RAW_OUTPUT = "raw_output.jsonl"
# The answers so far of Qwen's paid API or a model on our own GPU. Renamed to raw_output.jsonl when the run is complete.
PARTIAL_OUTPUT = "raw_output.jsonl.partial"


def load_experiment(experiment_id: str, experiments_root: str | Path) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    folder = Path(experiments_root) / experiment_id
    if not (folder / "experiment.json").is_file():
        raise ValueError(f"No experiment made by build-requests at {folder}")
    experiment = read_json(folder / "experiment.json")
    requests_path = folder / "requests.jsonl"
    if sha256_file(requests_path) != experiment["sha256"]["requests.jsonl"]:
        raise ValueError(f"{requests_path} was changed after it was built. Build a new experiment instead of editing it.")
    with requests_path.open(encoding="utf-8") as handle:
        return folder, experiment, [json.loads(line) for line in handle]


def requests_sent(run_folder: Path, info: dict[str, Any], requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Which of the experiment's requests a run was sent: all of them, except for a retry."""
    if not info.get("retry_of"):
        return requests
    with (run_folder / NATIVE_REQUESTS).open(encoding="utf-8") as handle:
        sent = {json.loads(line)["custom_id"] for line in handle}
    return [request for request in requests if request["request_id"] in sent]


@contextlib.contextmanager
def only_one_writer(experiment_folder: Path) -> Iterator[None]:
    """Other commands wait while one makes the table. Without this, two runs that end together undo each other's rows."""
    handle = os.open(experiment_folder, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(content: dict[str, Any], path: Path) -> None:
    # Whole: a Slurm job may start, and read this, while we are still writing.
    write_whole(path, json.dumps(content, indent=2, ensure_ascii=False) + "\n")
