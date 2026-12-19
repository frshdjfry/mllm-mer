"""Tests of the job list (registry.py) when two commands use it at the same time."""

from __future__ import annotations

import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from registry import append_registry_record, read_registry, update_job_status  # noqa: E402
from schemas import BatchJobRecord  # noqa: E402


def record(job_id: str) -> BatchJobRecord:
    return BatchJobRecord(experiment_id="e", job_id=job_id, submitted_at="", status="JOB_STATE_PENDING", input_jsonl_uri="",
                          output_uri_prefix="", result_collected="false", dataset_id="d", model="m", prompt_id="p", trials="1")


def add_jobs(path: Path, name: str) -> None:
    for number in range(40):
        append_registry_record(path, record(f"{name}{number}"))


def update_jobs(path: Path) -> None:
    for _ in range(80):
        update_job_status(path, "first", "JOB_STATE_RUNNING")


class RegistryTest(unittest.TestCase):
    def test_commands_running_at_once_lose_no_rows(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "jobs.csv"
            append_registry_record(path, record("first"))
            commands = [multiprocessing.Process(target=add_jobs, args=(path, name)) for name in ("a", "b")]
            commands.append(multiprocessing.Process(target=update_jobs, args=(path,)))
            for command in commands:
                command.start()
            for command in commands:
                command.join()
                self.assertEqual(command.exitcode, 0)
            expected = {"first"} | {f"{name}{number}" for name in ("a", "b") for number in range(40)}
            self.assertEqual(sorted(row.job_id for row in read_registry(path)), sorted(expected))


if __name__ == "__main__":
    unittest.main()
