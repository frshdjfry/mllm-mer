"""GPT backend: run requests on GPT-6.3 Astra through the OpenAI Responses API.

Reads a requests.jsonl written by `submit-experiment --backend gpt` (the same
request format as the Gemini batch and Qwen backends), sends each request to
OpenAI's Responses endpoint (audio on this model is Responses-only; it is not
supported on Chat Completions), and writes raw_output.jsonl in the same shape
as a Gemini batch output, so `collect-results` parses every backend the same way.

Audio is read from local files and sent inline as a base64 data URL (no
upload to OpenAI's Files API, and no GCS bucket). The API key comes from the
environment or a `.env` file in this folder (gitignored), never from code or
the command line:

    OPENAI_API_KEY=...
    OPENAI_BASE_URL=...   # optional; omit to use OpenAI's default endpoint

The Responses API has no batch mode for this project's use case (small,
per-file audio requests), so requests run one at a time, in this process,
when the experiment is submitted, the same way the qwen backend does. A run
that stops part-way can be resumed: answers already in
results/raw_output.jsonl.partial are kept and not paid for again.

    python -m gpt_api run --requests REQ.jsonl --output OUT.jsonl   # resume a stopped run

A finished run is never re-run (that would re-send and re-bill every request).
A request the API rejects (HTTP 400/422, or a completed-but-content-filtered
response) is logged in results/rejected_requests.jsonl and the run goes on;
it has no row in the results.

The model comes from each request line (`submit-experiment --model`), and is
expected to be gpt-6.3-astra: as of 2026-12-16, OpenAI's own pricing and
audio-understanding docs list it as the only model with audio input on the
Responses API.

Known limits this code does not check (OpenAI's docs, 2026-12-16): 20 minutes
per recording, and 64 MiB of decoded audio across a whole request including
earlier turns (not a concern here: one audio file per request). Inline data
URLs over 50 MiB are rejected; see MAX_BASE64_BYTES below, kept well under
that so the base64 prefix and overhead never push a request over the limit.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from provenance import code_version
from schemas import BatchJobSubmission, utc_now_iso

REPO_DIR = Path(__file__).resolve().parent
ENV_FILE = REPO_DIR / ".env"
OUTPUT_FILENAME = "raw_output.jsonl"
FAILURE_FILENAME = "run_failed.txt"
RUN_INFO_FILENAME = "run_info.json"
REJECTED_FILENAME = "rejected_requests.jsonl"
# HTTP statuses that reject one request (its content) rather than the whole run.
REJECTED_STATUSES = {400, 422}
# Stop if this many requests in a row are rejected before any is answered: likely a settings error.
MAX_REJECTED_BEFORE_ANY_ANSWER = 3
BACKEND = "gpt"
STOPPED = "JOB_STATE_STOPPED"  # stopped part-way; resumable
# OpenAI's inline data-URL limit is 50 MiB, including the "data:...;base64," prefix.
# Kept comfortably below that so the prefix and base64 overhead can never push it over.
MAX_BASE64_BYTES = 45 * 1024 * 1024
# Retries for rate limits and server errors.
MAX_ATTEMPTS = 5
# What is never sent, so the model's own default applies. Recorded with every experiment.
NOT_SENT = (
    "seed: the Responses API has no seed parameter (not sent; Chat Completions has one, but it does not "
    "support audio for this model); max_output_tokens: left to the model's default; see results/run_info.json"
)

# (Responses API keyword arguments) -> one response, as a dict (see extract_result)
CallFn = Callable[[dict[str, Any]], dict[str, Any]]

# gpt-6.3-astra's supported audio formats on the Responses API (OpenAI docs, 2026-12-16).
# Notably narrower than Qwen's: no FLAC, no AAC.
_AUDIO_FORMATS = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".pcm": "audio/pcm",
}
_SCHEMA_TYPE_MAP = {"STRING": "string", "NUMBER": "number", "INTEGER": "integer", "BOOLEAN": "boolean"}


class ContentFiltered(Exception):
    """The model returned a completed-but-filtered response (status incomplete, reason content_filter)."""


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
    """API key and base URL (base URL optional; '' means use the SDK's default)."""
    file_values = load_env_file()
    key = os.environ.get("OPENAI_API_KEY") or file_values.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL") or file_values.get("OPENAI_BASE_URL", "")
    if not key:
        raise ValueError(f"OPENAI_API_KEY is not set. Put it in {ENV_FILE} (gitignored), not in code.")
    return key, base_url


# --- request translation -----------------------------------------------------


def check_audio(path: str) -> str:
    """Raise if the file can't be sent inline (remote, missing, unsupported or too large); return its MIME type."""
    if "://" in path:
        raise ValueError(f"The gpt backend reads local audio files, not URIs: {path}")
    suffix = Path(path).suffix.lower()
    if suffix not in _AUDIO_FORMATS:
        raise ValueError(f"Unsupported audio format for GPT-6.3 Astra: {path} (supported: {sorted(_AUDIO_FORMATS)})")
    if not Path(path).is_file():
        raise ValueError(f"Audio file not found: {path}")
    encoded_size = 4 * ((Path(path).stat().st_size + 2) // 3)  # base64 length, without reading the file
    if encoded_size >= MAX_BASE64_BYTES:
        raise ValueError(
            f"{path} is too large to send inline ({encoded_size} bytes as base64; kept under "
            f"{MAX_BASE64_BYTES}, below OpenAI's 50 MiB data-URL limit). Shorten or compress it."
        )
    return _AUDIO_FORMATS[suffix]


def check_all_audio(requests: list[dict[str, Any]]) -> None:
    """Check every audio file before anything is sent, so one bad file can't stop a run half-way (and half-paid)."""
    problems = []
    for request in requests:
        for message in request["request"]["contents"]:
            for part in message["parts"]:
                if "file_data" in part:
                    try:
                        check_audio(part["file_data"]["file_uri"])
                    except ValueError as error:
                        problems.append(str(error))
    if problems:
        raise ValueError("Nothing was sent; fix these audio files first:\n  " + "\n  ".join(sorted(set(problems))))


def audio_part(path: str) -> dict[str, Any]:
    """A local audio file as an inline input_audio content item (Responses API)."""
    mime_type = check_audio(path)
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "input_audio", "audio_url": f"data:{mime_type};base64,{encoded}"}


def to_json_schema_format(gemini_schema: dict[str, Any]) -> dict[str, Any]:
    """Convert the shared Gemini-style responseSchema into a Responses API text.format (strict JSON schema)."""
    properties = {
        key: {"type": _SCHEMA_TYPE_MAP[value["type"]]} for key, value in gemini_schema["properties"].items()
    }
    return {
        "type": "json_schema",
        "name": "response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties.keys()),
            "additionalProperties": False,
        },
    }


def request_to_responses_kwargs(request: dict[str, Any]) -> dict[str, Any]:
    """Turn one batch request line into Responses API arguments, keeping the order of its parts."""
    body = request["request"]
    content: list[dict[str, Any]] = []
    for message in body["contents"]:
        for part in message["parts"]:
            if "file_data" in part:
                content.append(audio_part(part["file_data"]["file_uri"]))
            elif "text" in part:
                content.append({"type": "input_text", "text": part["text"]})
    generation = body.get("generationConfig", {})
    kwargs: dict[str, Any] = {
        "model": body["model"],
        "input": [{"role": "user", "content": content}],
        "temperature": float(generation.get("temperature", 1.0)),
    }
    if generation.get("responseMimeType") == "application/json":
        kwargs["text"] = {"format": to_json_schema_format(generation["responseSchema"])}
    if generation.get("topP") is not None:
        kwargs["top_p"] = generation["topP"]
    # seed is not sent: see NOT_SENT (the Responses API has no seed parameter).
    return kwargs


def sent_settings(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The arguments as sent, without the (large) audio data."""
    return {key: value for key, value in kwargs.items() if key != "input"}


def output_line(custom_id: str, response: dict[str, Any]) -> dict[str, Any]:
    """Same shape as a Gemini batch output line; modelVersion becomes the model_served column."""
    return {
        "custom_id": custom_id,
        "response": {
            "candidates": [{"content": {"parts": [{"text": response["text"]}]}, "finishReason": response["finish_reason"]}],
            "modelVersion": response["model"],
            "usageMetadata": response["usage"],
        },
        "gpt": {
            "response_id": response["id"],
            "sent": response["sent"],
            # Which code produced this answer (a resumed run can mix commits).
            "code_commit": response.get("code_commit", ""),
        },
    }


def commit_label(version: dict[str, Any]) -> str:
    """Commit id, with '+uncommitted' if the checkout had uncommitted changes (as in the results table)."""
    label = version.get("commit") or "not_recorded"
    return label + "+uncommitted" if version.get("uncommitted_changes") else label


def resume_command(requests_path: str | Path, output_path: str | Path) -> str:
    return f"python -m gpt_api run --requests {requests_path} --output {output_path}"


# --- calling the API -----------------------------------------------------------


def build_openai_call(api_key: str, base_url: str) -> CallFn:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url or None, max_retries=0)

    def call(kwargs: dict[str, Any]) -> dict[str, Any]:
        return extract_result(client.responses.create(**kwargs))

    return call


def extract_result(response: Any) -> dict[str, Any]:
    """One Responses API answer as a plain dict: text, model, usage, finish reason.

    Raises ContentFiltered if the response completed but was blocked by content
    filtering, so the run loop logs it as a per-request rejection, like an HTTP 400.
    """
    incomplete_details = getattr(response, "incomplete_details", None)
    reason = getattr(incomplete_details, "reason", None) if incomplete_details else None
    if response.status != "completed" and reason == "content_filter":
        raise ContentFiltered(f"content_filter: response {response.id}")
    usage = getattr(response, "usage", None)
    usage_dict = (usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)) if usage else {}
    return {
        "id": response.id,
        "model": response.model,
        "finish_reason": response.status if response.status == "completed" else f"incomplete:{reason}",
        "usage": usage_dict,
        "text": response.output_text or "",
    }


def is_retryable(error: BaseException) -> bool:
    status = getattr(error, "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return type(error).__name__ in {"APIConnectionError", "APITimeoutError"}


def is_rejection(error: BaseException) -> bool:
    if isinstance(error, ContentFiltered):
        return True
    return getattr(error, "status_code", None) in REJECTED_STATUSES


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


def read_requests(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(
    requests_path: Path,
    output_path: Path,
    call: CallFn | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Run every request and write the output atomically. Returns the number of requests.

    Answers are appended to OUT.partial as they arrive; if the run stops, the
    next run skips the requests already answered there. Each attempt is kept
    in run_info.json ("attempts"), so a resumed run's provenance is complete.
    """
    if output_path.is_file():
        raise ValueError(
            f"{output_path} already exists: this run finished. Running it again would re-send and re-bill every "
            "request and replace the answers. To really start over, move that file away first."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failure_path = output_path.parent / FAILURE_FILENAME
    failure_path.unlink(missing_ok=True)
    partial_path = output_path.with_suffix(output_path.suffix + ".partial")
    rejected_path = output_path.parent / REJECTED_FILENAME
    info_path = output_path.parent / RUN_INFO_FILENAME
    earlier_attempts = read_attempts(info_path)
    info: dict[str, Any] = {
        "backend": BACKEND,
        "started_at": utc_now_iso(),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "code_version": code_version(),
        "not_sent": NOT_SENT,
    }
    try:
        requests = read_requests(requests_path)
        info["models_requested"] = sorted({request["request"]["model"] for request in requests})
        if call is None:
            import openai

            info["openai_sdk"] = openai.__version__
            api_key, base_url = api_settings()
            info["base_url"] = base_url or "default"
            call = build_openai_call(api_key, base_url)
        done, dropped = answered_ids(partial_path)
        info["resumed_answers"] = len(done)
        if dropped:
            info["dropped_incomplete_last_line"] = True  # cut off mid-write; that request is asked again
        pending = [request for request in requests if request["custom_id"] not in done]
        check_all_audio(pending)
        commit = commit_label(info["code_version"])
        served: set[str] = set()
        usage_totals: dict[str, int] = {}
        answered = rejected = 0
        info["answered_this_attempt"] = 0
        with partial_path.open("a", encoding="utf-8") as handle:
            for request in pending:
                kwargs = request_to_responses_kwargs(request)
                try:
                    response = call_with_retries(call, kwargs, sleep=sleep)
                except Exception as error:  # noqa: BLE001 - only per-request rejections are kept going
                    if not is_rejection(error):
                        raise
                    rejected += 1
                    log_rejection(rejected_path, request["custom_id"], error)
                    if answered == 0 and rejected >= MAX_REJECTED_BEFORE_ANY_ANSWER:
                        raise RuntimeError(
                            f"The first {rejected} requests were all rejected; this looks like a settings problem, "
                            f"not one bad song. See {rejected_path}."
                        ) from error
                    continue
                response["sent"] = sent_settings(kwargs)
                response["code_commit"] = commit
                handle.write(json.dumps(output_line(request["custom_id"], response)) + "\n")
                handle.flush()
                answered += 1
                info["answered_this_attempt"] = answered
                served.add(response["model"])
                for key, value in response["usage"].items():
                    if isinstance(value, int):
                        usage_totals[key] = usage_totals.get(key, 0) + value
                info["models_served"] = sorted(served)
                info["usage_totals_this_run"] = usage_totals
        os.replace(partial_path, output_path)
        info.update({"finished_at": utc_now_iso(), "requests": len(requests), "rejected_this_attempt": rejected})
        if rejected:
            print(f"Warning: {rejected} requests were rejected by the API and have no answer; see {rejected_path}",
                  file=sys.stderr)
        return len(requests)
    except BaseException:
        failure_path.write_text(traceback.format_exc(), encoding="utf-8")
        info["failed_at"] = utc_now_iso()
        raise
    finally:
        # The latest attempt at the top level, and every attempt (including this one) under "attempts".
        info_path.write_text(json.dumps({**info, "attempts": [*earlier_attempts, info]}, indent=2), encoding="utf-8")


def read_attempts(info_path: Path) -> list[dict[str, Any]]:
    """Earlier attempts recorded in run_info.json (a file from before "attempts" counts as one attempt)."""
    if not info_path.is_file():
        return []
    previous = json.loads(info_path.read_text(encoding="utf-8"))
    if "attempts" in previous:
        return previous["attempts"]
    return [previous]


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


# --- launcher: same interface as VertexBatchClient and QwenApiClient -----------


class GptApiClient:
    """Runs the requests in this process at submit time. Job ids are `gpt:<output dir>`."""

    def __init__(self, call: CallFn | None = None) -> None:
        self.call = call

    def upload_file(self, local_path: Path, uri: str) -> str:
        return uri  # nothing to upload: audio is sent inline with each request

    def submit_batch_job(self, display_name: str, model: str, input_jsonl_uri: str, output_uri_prefix: str) -> BatchJobSubmission:
        output_dir = Path(output_uri_prefix)
        submitted_at = utc_now_iso()
        try:
            run(Path(input_jsonl_uri), output_dir / OUTPUT_FILENAME, call=self.call)
            status = "JOB_STATE_SUCCEEDED"
        except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - recorded in the registry and run_failed.txt
            # Ctrl-C included: the experiment must still reach the registry, or its paid answers are never collected.
            reason = "interrupted (Ctrl-C)" if isinstance(error, KeyboardInterrupt) else str(error)
            print(
                f"GPT run stopped: {reason}\nDetails: {output_dir / FAILURE_FILENAME}\n"
                f"Answers so far are kept. Resume with:\n  {resume_command(input_jsonl_uri, output_dir / OUTPUT_FILENAME)}"
                "\nthen run collect-results.",
                file=sys.stderr,
            )
            status = STOPPED
        return BatchJobSubmission(
            job_id=f"{BACKEND}:{output_dir.resolve()}",
            status=status,
            submitted_at=submitted_at,
            input_jsonl_uri=str(input_jsonl_uri),
            output_uri_prefix=str(output_dir),
        )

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPT-6.3 Astra requests through the OpenAI Responses API.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Run (or resume) a requests.jsonl and write raw_output.jsonl.")
    run_parser.add_argument("--requests", required=True, type=Path)
    run_parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    count = run(args.requests, args.output)
    print(f"Wrote {count} responses to {args.output}")


if __name__ == "__main__":
    main()
