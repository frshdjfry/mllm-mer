from __future__ import annotations

import contextlib
import csv
import fcntl
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

from schemas import BatchJobRecord

REGISTRY_FIELDS = list(BatchJobRecord.__dataclass_fields__.keys())


@contextlib.contextmanager
def only_one_writer(path: Path) -> Iterator[None]:
    """Other commands wait while one changes the job list. Without this, two at once undo each other's rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def check_registry(path: Path) -> None:
    """Can the job list be read and written? Asked before sending, when it can still be put right."""
    with only_one_writer(path):
        read_registry(path)
        tempfile.TemporaryFile(dir=path.parent).close()  # write_registry makes a new file here


def append_registry_record(path: Path, record: BatchJobRecord) -> None:
    with only_one_writer(path):
        write_registry(path, read_registry(path) + [record])


def read_registry(path: Path) -> list[BatchJobRecord]:
    if not path.exists():
        return []
    # utf-8-sig: Excel puts a hidden mark at the start of a CSV file.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        try:
            return [BatchJobRecord(**row) for row in csv.DictReader(handle)]
        except TypeError as error:  # a column is missing or unknown
            raise ValueError(f"The job list {path} cannot be read; was it edited by hand? ({error})") from error


def write_registry(path: Path, records: list[BatchJobRecord]) -> None:
    # Write to a temporary file and swap it in, so an interrupted write never
    # leaves a truncated registry.
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REGISTRY_FIELDS)
            writer.writeheader()
            for record in records:
                writer.writerow(record.__dict__)
        if path.exists():
            os.chmod(tmp_name, path.stat().st_mode & 0o777)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def mark_job_collected(path: Path, job_id: str, status: str) -> None:
    with only_one_writer(path):
        records = read_registry(path)
        for record in records:
            if record.job_id == job_id:
                record.result_collected = "true"
                record.status = status
        write_registry(path, records)


def update_job_status(path: Path, job_id: str, status: str) -> None:
    with only_one_writer(path):
        records = read_registry(path)
        for record in records:
            if record.job_id == job_id:
                record.status = status
        write_registry(path, records)


def pending_collection_records(path: Path) -> list[BatchJobRecord]:
    return [record for record in read_registry(path) if record.result_collected.lower() != "true"]
