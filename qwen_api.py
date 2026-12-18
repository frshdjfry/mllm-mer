"""Calls Qwen Omni models through Alibaba Cloud Model Studio.

run_experiment.py prepares the requests (formatters.py) and calls answer_requests. They go
to the OpenAI-compatible Chat Completions endpoint one at a time, because Model Studio has
no batch API for these models in Singapore. Each answer is saved as it arrives, in the same
shape as a Gemini batch output line.

The API key and endpoint come from the environment or a `.env` file in this folder
(gitignored), never from code or the command line:

    DASHSCOPE_API_KEY=...
    QWEN_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1

A request the API rejects (HTTP 400/422, e.g. content inspection) is logged in
rejected_requests.jsonl and the run goes on.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from schemas import utc_now_iso

REPO_DIR = Path(__file__).resolve().parent
ENV_FILE = REPO_DIR / ".env"
OUTPUT_FILENAME = "raw_output.jsonl"
REJECTED_FILENAME = "rejected_requests.jsonl"
# HTTP statuses that reject one request (its content) rather than the whole run.
REJECTED_STATUSES = {400, 422}
# Stop if this many requests in a row are rejected before any is answered: likely a settings error.
MAX_REJECTED_BEFORE_ANY_ANSWER = 3
STOPPED = "JOB_STATE_STOPPED"  # stopped part-way; resumable
# Retries for rate limits and server errors (Qwen3.5-Omni-Plus allows 60 requests per minute).
MAX_ATTEMPTS = 5

# (chat-completions keyword arguments) -> one streamed response, as a dict (see collect_stream)
CallFn = Callable[[dict[str, Any]], dict[str, Any]]

# --- settings ------------------------------------------------------------------


def load_env_file(path: Path | None = None) -> dict[str, str]:
    """KEY=VALUE lines from a .env file (comments and blank lines skipped)."""
    path = path or ENV_FILE
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    return values


def api_settings() -> tuple[str, str]:
    """API key and base URL: environment variables first, then .env."""
    file_values = load_env_file()
    key = os.environ.get("DASHSCOPE_API_KEY") or file_values.get("DASHSCOPE_API_KEY", "")
    base_url = os.environ.get("QWEN_BASE_URL") or file_values.get("QWEN_BASE_URL", "")
    if not key:
        raise ValueError(f"DASHSCOPE_API_KEY is not set. Put it in {ENV_FILE} (gitignored), not in code.")
    if not base_url:
        raise ValueError(
            f"QWEN_BASE_URL is not set. Put it in {ENV_FILE}, e.g. "
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
        )
    return key, base_url


def sent_settings(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The arguments as sent, without the (large) audio data."""
    return {key: value for key, value in kwargs.items() if key != "messages"}


def output_line(custom_id: str, response: dict[str, Any]) -> dict[str, Any]:
    """Same shape as a Gemini batch output line; modelVersion becomes the model_served column."""
    return {
        "custom_id": custom_id,
        "response": {
            "candidates": [{"content": {"parts": [{"text": response["text"]}]}, "finishReason": response["finish_reason"]}],
            "modelVersion": response["model"],
            "usageMetadata": response["usage"],
        },
        "qwen": {
            "request_id": response["id"],
            "reasoning": response["reasoning"],
            "sent": response["sent"],
            # Which code produced this answer (a resumed run can mix commits).
            "code_commit": response.get("code_commit", ""),
        },
    }


def commit_label(version: dict[str, Any]) -> str:
    """Commit id, with '+uncommitted' if the checkout had uncommitted changes (as in the results table)."""
    label = version.get("commit") or "not_recorded"
    return label + "+uncommitted" if version.get("uncommitted_changes") else label


# --- calling the API -----------------------------------------------------------


def build_openai_call(api_key: str, base_url: str) -> CallFn:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)

    def call(kwargs: dict[str, Any]) -> dict[str, Any]:
        return collect_stream(client.chat.completions.create(**kwargs))

    return call


def collect_stream(chunks) -> dict[str, Any]:
    """Join a streamed answer into one record: text, reasoning (if any), model, usage, finish reason."""
    text: list[str] = []
    reasoning: list[str] = []
    result: dict[str, Any] = {"id": "", "model": "", "finish_reason": "", "usage": {}}
    for chunk in chunks:
        result["id"] = result["id"] or getattr(chunk, "id", "") or ""
        result["model"] = getattr(chunk, "model", "") or result["model"]
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            result["usage"] = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        for choice in getattr(chunk, "choices", None) or []:
            delta = choice.delta
            if getattr(delta, "content", None):
                text.append(delta.content)
            if getattr(delta, "reasoning_content", None):
                reasoning.append(delta.reasoning_content)
            if choice.finish_reason:
                result["finish_reason"] = choice.finish_reason
    result["text"] = "".join(text)
    result["reasoning"] = "".join(reasoning)
    return result


def is_retryable(error: BaseException) -> bool:
    status = getattr(error, "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return type(error).__name__ in {"APIConnectionError", "APITimeoutError"}


# Alibaba's content inspection can also stop an answer mid-stream; the SDK then raises a
# plain APIError with no status code. That is a per-song refusal, like HTTP 400.
CONTENT_INSPECTION_MESSAGE = "inappropriate content"


def is_rejection(error: BaseException) -> bool:
    if getattr(error, "status_code", None) in REJECTED_STATUSES:
        return True
    return CONTENT_INSPECTION_MESSAGE in str(error).lower()


def call_with_retries(call: CallFn, kwargs: dict[str, Any], sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call(kwargs)
        except Exception as error:  # noqa: BLE001 - re-raised unless retryable
            if attempt == MAX_ATTEMPTS or not is_retryable(error):
                raise
            sleep(min(60.0, 2.0 ** attempt))
    raise AssertionError("unreachable")


# --- the run -------------------------------------------------------------------


def answer_requests(
    request_ids: list[str],
    kwargs_for: Callable[[str], dict[str, Any]],
    partial_path: Path,
    rejected_path: Path,
    call: CallFn,
    info: dict[str, Any],
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Send the requests one at a time, adding each answer to partial_path as it arrives.

    kwargs_for gives the arguments of one request. info is the record of this attempt:
    it must have code_version, and is kept up to date, so it is right even if this stops.
    """
    commit = commit_label(info["code_version"])
    served: set[str] = set()
    usage_totals: dict[str, int] = {}
    answered = rejected = 0
    info["answered_this_attempt"] = info["rejected_this_attempt"] = 0
    with partial_path.open("a", encoding="utf-8") as handle:
        for custom_id in request_ids:
            kwargs = kwargs_for(custom_id)
            try:
                response = call_with_retries(call, kwargs, sleep=sleep)
            except Exception as error:  # noqa: BLE001 - only per-request rejections are kept going
                if not is_rejection(error):
                    raise
                rejected += 1
                info["rejected_this_attempt"] = rejected
                log_rejection(rejected_path, custom_id, error)
                if answered == 0 and rejected >= MAX_REJECTED_BEFORE_ANY_ANSWER:
                    raise RuntimeError(
                        f"The first {rejected} requests were all rejected; this looks like a settings problem, "
                        f"not one bad song. See {rejected_path}."
                    ) from error
                continue
            response["sent"] = sent_settings(kwargs)
            response["code_commit"] = commit
            handle.write(json.dumps(output_line(custom_id, response)) + "\n")
            handle.flush()
            answered += 1
            info["answered_this_attempt"] = answered
            served.add(response["model"])
            for key, value in response["usage"].items():
                if isinstance(value, int):
                    usage_totals[key] = usage_totals.get(key, 0) + value
            info["models_served"] = sorted(served)
            info["usage_totals_this_run"] = usage_totals


def answered_ids(partial_path: Path) -> tuple[set[str], bool]:
    """custom_ids already answered in OUT.partial. A last line cut off mid-write is removed (and reported)."""
    if not partial_path.is_file():
        return set(), False
    lines = [line for line in partial_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids: set[str] = set()
    for index, line in enumerate(lines):
        try:
            ids.add(json.loads(line)["custom_id"])
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError(f"{partial_path} line {index + 1} is not valid JSON; it was not the last line, "
                                 "so it was not cut off by a stop. Check the file.") from None
            partial_path.write_text("".join(kept + "\n" for kept in lines[:-1]), encoding="utf-8")
            return ids, True
    return ids, False


def log_rejection(path: Path, custom_id: str, error: BaseException) -> None:
    with path.open("a", encoding="utf-8") as handle:
        record = {"custom_id": custom_id, "status_code": getattr(error, "status_code", None),
                  "error": str(error), "at": utc_now_iso()}
        handle.write(json.dumps(record) + "\n")


# --- for collect-results: same interface as VertexBatchClient ----------------------


class QwenApiClient:
    """Looks up a run that already happened. Job ids are `qwen:<output dir>`."""

    def get_job_status(self, job_id: str, output_uri_prefix: str = "") -> str:
        output_dir = Path(job_id.partition(":")[2])
        if (output_dir / OUTPUT_FILENAME).is_file():
            return "JOB_STATE_SUCCEEDED"
        # Runs are synchronous, so no output means it stopped. Not "finished": the
        # job stays pending in the registry until it is resumed and collected.
        return STOPPED

    def get_batch_job(self, job_id: str) -> str:
        return job_id

    def download_job_output_text(self, batch_job: Any, output_uri_prefix: str | None = None) -> str:
        output_dir = Path(output_uri_prefix or "")
        rejected = output_dir / REJECTED_FILENAME
        if rejected.is_file():
            count = sum(1 for line in rejected.read_text(encoding="utf-8").splitlines() if line.strip())
            print(f"Warning: {count} requests in {output_dir.parent.name} were rejected by the API and have no "
                  f"results row; see {rejected}", file=sys.stderr)
        return (output_dir / OUTPUT_FILENAME).read_text(encoding="utf-8")

    def job_is_finished(self, status: str) -> bool:
        return status == "JOB_STATE_SUCCEEDED"

    def job_succeeded(self, status: str) -> bool:
        return status == "JOB_STATE_SUCCEEDED"
