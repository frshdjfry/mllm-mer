"""Sends GPT runs through OpenAI's Batch API, and gets their answers.

run_experiment.py prepares the requests (formatters.py) and calls upload_audio, upload_requests and
submit_batch_job. collect.py uses the same calls as for Gemini. One run is one job, and each song is
uploaded once per run. Why: docs/decisions.md, 2026-12-20.

The API key comes from the environment or a `.env` file in this folder (gitignored), never from code
or the command line:

    OPENAI_API_KEY=...
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qwen_api import ENV_FILE, load_env_file
from schemas import BatchJobSubmission

# Written out, so that a setting on this computer cannot send the songs somewhere else.
BASE_URL = "https://api.openai.com/v1"
ENDPOINT = "/v1/responses"  # also in each request (formatters.py)
# A job takes 24 hours at most. After this, OpenAI deletes the songs and the request file itself.
UPLOADS_EXPIRE = {"anchor": "created_at", "seconds": 2 * 24 * 3600}
# The most that one request file may hold.
MAX_REQUESTS = 50_000
MAX_FILE_BYTES = 200 * 1000 * 1000

# OpenAI's names for how a job is doing, in the words we use for every model.
STATUSES = {
    "validating": "JOB_STATE_PENDING", "in_progress": "JOB_STATE_RUNNING", "finalizing": "JOB_STATE_RUNNING",
    "cancelling": "JOB_STATE_RUNNING", "completed": "JOB_STATE_SUCCEEDED", "failed": "JOB_STATE_FAILED",
    "expired": "JOB_STATE_EXPIRED", "cancelled": "JOB_STATE_CANCELLED",
}


class OpenAIBatchClient:
    def __init__(self, client: Any | None = None) -> None:
        self.client = client or connect(api_key())

    # --- sending --------------------------------------------------------------------

    def upload_audio(self, path: Path, sha256: str) -> str:
        """Upload one song. Returns the ID that OpenAI gives it."""
        audio = path.read_bytes()
        # Checked here too, because OpenAI gives no checksum, and uploading many songs takes a while.
        if hashlib.sha256(audio).hexdigest() != sha256:
            raise ValueError(f"{path} was changed after it was checked; nothing was sent.")
        # Not its own name, which could tell the model which song it is.
        name = f"{sha256[:16]}{path.suffix.lower()}"
        return self.client.files.create(file=(name, audio), purpose="user_data", expires_after=UPLOADS_EXPIRE).id

    def upload_requests(self, requests: list[dict[str, Any]]) -> str:
        """Upload the request file. Returns its ID."""
        return self.client.files.create(file=("requests.jsonl", as_file(requests)), purpose="batch", expires_after=UPLOADS_EXPIRE).id

    def submit_batch_job(self, name: str, input_file_id: str) -> BatchJobSubmission:
        """Make the job. Asked only once: after a lost connection, asking again could make a second job."""
        job = self.client.with_options(max_retries=0).batches.create(
            input_file_id=input_file_id, endpoint=ENDPOINT, completion_window="24h",
            metadata={"run": name},  # shown in OpenAI's list of jobs
        )
        return BatchJobSubmission(
            job_id=job.id, status=status_of(job), submitted_at=datetime.now(timezone.utc).isoformat(),
            input_jsonl_uri=input_file_id, output_uri_prefix="",
        )

    # --- collecting -----------------------------------------------------------------

    def get_batch_job(self, job_id: str) -> Any:
        return self.client.batches.retrieve(job_id)

    def get_job_status(self, job_id: str) -> str:
        return status_of(self.get_batch_job(job_id))

    def job_is_finished(self, status: str) -> bool:
        return status in {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_EXPIRED", "JOB_STATE_CANCELLED"}

    def job_succeeded(self, status: str) -> bool:
        return status == "JOB_STATE_SUCCEEDED"

    def why_rejected(self, job_id: str) -> str:
        """OpenAI checks the request file only after it has made the job. If the file does not pass, no song
        is processed. Returns the reasons, or "" if the job was not rejected."""
        job = self.get_batch_job(job_id)
        if job.status != "failed" or job.output_file_id or job.error_file_id:
            return ""
        errors = (job.errors.data if job.errors else None) or []
        reasons = [f"{error.code}: {error.message}" + (f" (line {error.line})" if error.line else "") for error in errors]
        return "; ".join(reasons[:5]) + (f"; and {len(reasons) - 5} more" if len(reasons) > 5 else "") or "no reason given"

    def download_job_output_text(self, batch_job: Any, output_uri_prefix: str | None = None) -> str:
        """The answers, and after them the requests that failed, which OpenAI keeps in a second file."""
        texts = [self.client.files.content(file_id).content.decode("utf-8")
                 for file_id in (batch_job.output_file_id, batch_job.error_file_id) if file_id]
        return "".join(text.rstrip("\n") + "\n" for text in texts if text.strip())


def connect(key: str) -> Any:
    from openai import OpenAI

    # Uploads and questions may be repeated when the connection is bad: a song uploaded twice does no harm.
    return OpenAI(api_key=key, base_url=BASE_URL, max_retries=5)


def api_key() -> str:
    """From the environment, or else from .env."""
    key = (os.environ.get("OPENAI_API_KEY") or load_env_file().get("OPENAI_API_KEY", "")).strip()
    if not key:
        raise ValueError(f"OPENAI_API_KEY is not set. Put it in {ENV_FILE} (gitignored), not in code.")
    if key.split() != [key]:  # the message must not show the key
        raise ValueError("OPENAI_API_KEY contains a space or a line break. Set it again.")
    return key


def status_of(job: Any) -> str:
    return STATUSES.get(job.status, "JOB_STATE_UNKNOWN")


def as_file(requests: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests).encode("utf-8")


def check_size(requests: list[dict[str, Any]]) -> None:
    """One run is one job, so all its requests have to fit into one file."""
    size = len(as_file(requests))
    if len(requests) > MAX_REQUESTS or size > MAX_FILE_BYTES:
        raise ValueError(
            f"This run has {len(requests)} requests in a file of {size / 1e6:.0f} MB. OpenAI accepts {MAX_REQUESTS} requests and "
            f"{MAX_FILE_BYTES / 1e6:.0f} MB per job. Split the songs or the prompts over several experiments."
        )
