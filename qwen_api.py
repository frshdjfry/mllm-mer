"""Calls Qwen Omni models through Alibaba Cloud Model Studio.

run_experiment.py prepares the requests (formatters.py) and calls answer_requests. They go
to the OpenAI-compatible Chat Completions endpoint one at a time, because Model Studio has
no batch API for these models in Singapore. Each answer is saved as it arrives, in the same
shape as a Gemini batch output line.

The API key and endpoint come from the environment or a `.env` file in this folder
(gitignored), never from code or the command line:

    DASHSCOPE_API_KEY=...
    QWEN_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1

When a request fails (docs/decisions.md, 2026-12-20):
1. It is noted in rejected_requests.jsonl, whatever the reason, and the run goes on.
2. Five failed requests in a row stop the run.
3. Only if there was no reply at all do we wait a few seconds and ask again first. An answer that
   broke off is a reply.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from schemas import utc_now_iso, write_whole

REPO_DIR = Path(__file__).resolve().parent
ENV_FILE = REPO_DIR / ".env"
OUTPUT_FILENAME = "raw_output.jsonl"
REJECTED_FILENAME = "rejected_requests.jsonl"
STOPPED = "JOB_STATE_STOPPED"  # stopped part-way; resumable
# How often a request is sent before it counts as failed, if there is no reply at all.
MAX_ATTEMPTS = 5
MAX_FAILURES_IN_A_ROW = 5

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
    key, base_url = key.strip(), base_url.strip()
    if not key:
        raise ValueError(f"DASHSCOPE_API_KEY is not set. Put it in {ENV_FILE} (gitignored), not in code.")
    if not base_url:
        raise ValueError(
            f"QWEN_BASE_URL is not set. Put it in {ENV_FILE}, e.g. "
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
        )
    if key.split() != [key]:  # the message must not show the key
        raise ValueError("DASHSCOPE_API_KEY contains a space or a line break. Set it again.")
    return key, base_url


def hide_key(text: str) -> str:
    """Error messages can quote the key; take it out before they are shown or saved."""
    for value in (os.environ.get("DASHSCOPE_API_KEY", ""), load_env_file().get("DASHSCOPE_API_KEY", "")):
        if value.strip():
            text = text.replace(value.strip(), "<key hidden>")
    return text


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


class IncompleteAnswer(Exception):
    """The answer broke off: the stream ended without saying why the model stopped."""


def collect_stream(chunks) -> dict[str, Any]:
    """Join a streamed answer into one record: text, reasoning (if any), model, usage, finish reason.

    The openai package gives the same error for a connection lost during an answer as for no connection
    at all. Only here can we tell them apart: Qwen had accepted the request, so it may cost money, even if
    no word of the answer arrived. That becomes an IncompleteAnswer, which is not asked again.
    """
    text: list[str] = []
    reasoning: list[str] = []
    result: dict[str, Any] = {"id": "", "model": "", "finish_reason": "", "usage": {}}
    for chunk in until_it_breaks_off(chunks):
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
    if not result["finish_reason"]:
        raise IncompleteAnswer("The answer broke off before the model finished.")
    result["text"] = "".join(text)
    result["reasoning"] = "".join(reasoning)
    return result


def until_it_breaks_off(chunks: Iterable[Any]) -> Iterator[Any]:
    try:
        yield from chunks
    except Exception as error:
        if no_reply(error):
            raise IncompleteAnswer(f"The answer broke off before the model finished: {error}") from error
        raise


class TooManyFailures(Exception):
    """Several requests in a row failed, which points to the account or the connection, not to the songs."""


def no_reply(error: BaseException) -> bool:
    """Was the request not handled at all? Too many requests (429), a server error, or no connection."""
    status = getattr(error, "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return type(error).__name__ in {"APIConnectionError", "APITimeoutError"}


def never_connected(error: BaseException) -> bool:
    """Did the request certainly not reach Qwen? The openai package keeps the reason as the error's cause."""
    return no_reply(error) and type(error.__cause__).__name__ in {"ConnectError", "ConnectTimeout"}


def describe_error(error: BaseException) -> str:
    """The message, with the reply's body if the message leaves it out (it can be just "Error code: 400")."""
    message, body = str(error), str(getattr(error, "body", None) or "")
    return message if not body or body in message else f"{message} - {body}"


def call_with_retries(call: CallFn, kwargs: dict[str, Any], sleep: Callable[[float], None] | None = None) -> dict[str, Any]:
    """Ask, and ask again if there was no reply. The error raised says in never_reached if no attempt reached Qwen."""
    never_reached = True
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call(kwargs)
        except Exception as error:  # noqa: BLE001 - raised again unless there was no reply
            never_reached = never_reached and never_connected(error)
            if attempt == MAX_ATTEMPTS or not no_reply(error):
                error.never_reached = never_reached
                raise
            (sleep or time.sleep)(min(60.0, 2.0 ** attempt))
    raise AssertionError("unreachable")


# --- the run -------------------------------------------------------------------


def answer_requests(
    request_ids: list[str],
    kwargs_for: Callable[[str], dict[str, Any]],
    partial_path: Path,
    rejected_path: Path,
    call: CallFn,
    info: dict[str, Any],
    sleep: Callable[[float], None] | None = None,
) -> None:
    """Send the requests one at a time, adding each answer to partial_path as it arrives.

    kwargs_for gives the arguments of one request. info is the record of this attempt:
    it must have code_version, and is kept up to date, so it is right even if this stops.
    A failed request is noted in rejected_path and passed over, until too many fail in a row.
    A problem on our side, such as a changed audio file, comes from kwargs_for and stops the run at once.
    """
    commit = commit_label(info["code_version"])
    served: set[str] = set()
    usage_totals: dict[str, int] = {}
    in_a_row = 0
    info["answered_this_attempt"] = info["failed_this_attempt"] = 0
    with partial_path.open("a", encoding="utf-8") as handle:
        for custom_id in request_ids:
            info["stopped_at_request"] = custom_id  # removed below if nothing stops the run
            kwargs = kwargs_for(custom_id)
            try:
                response = call_with_retries(call, kwargs, sleep=sleep)
            except Exception as error:  # noqa: BLE001 - one rule for every reason
                log_failure(rejected_path, custom_id, error)
                info["failed_this_attempt"] += 1
                in_a_row += 1
                if in_a_row == MAX_FAILURES_IN_A_ROW and custom_id != request_ids[-1]:
                    raise TooManyFailures(
                        f"{in_a_row} requests in a row failed. That usually means a problem with the account or the connection: "
                        "solve it before continuing. In a retry, the songs may just have been refused again. "
                        f"The last error: {describe_error(error)}") from error
                continue
            in_a_row = 0
            response["sent"] = sent_settings(kwargs)
            response["code_commit"] = commit
            handle.write(json.dumps(output_line(custom_id, response)) + "\n")
            handle.flush()
            info["answered_this_attempt"] += 1
            served.add(response["model"])
            for key, value in response["usage"].items():
                if isinstance(value, int):
                    usage_totals[key] = usage_totals.get(key, 0) + value
            info["models_served"] = sorted(served)
            info["usage_totals_this_run"] = usage_totals
    info.pop("stopped_at_request", None)


def answered_ids(partial_path: Path) -> tuple[set[str], bool]:
    """custom_ids already answered in OUT.partial. A last line cut off mid-write is removed (and reported)."""
    if not partial_path.is_file():
        return set(), False
    lines = [line for line in partial_path.read_text(encoding="utf-8").split("\n") if line.strip()]
    ids: set[str] = set()
    for index, line in enumerate(lines):
        try:
            ids.add(json.loads(line)["custom_id"])
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError(f"{partial_path} line {index + 1} is not valid JSON; it was not the last line, "
                                 "so it was not cut off by a stop. Check the file.") from None
            write_whole(partial_path, "".join(kept + "\n" for kept in lines[:-1]))
            return ids, True
    return ids, False


def failed_ids(rejected_path: Path) -> set[str]:
    """Requests that failed earlier in this run. resume-run does not send them again (docs/decisions.md, 2026-12-20)."""
    if not rejected_path.is_file():
        return set()
    return {json.loads(line)["custom_id"] for line in rejected_path.read_text(encoding="utf-8").split("\n") if line.strip()}


def nothing_reached_qwen(partial_path: Path, rejected_path: Path) -> bool:
    """Did every request of this run fail without a connection?"""
    if answered_ids(partial_path)[0] or not rejected_path.is_file():
        return False
    failures = [json.loads(line) for line in rejected_path.read_text(encoding="utf-8").split("\n") if line.strip()]
    return bool(failures) and all(failure.get("never_reached") for failure in failures)


def log_failure(path: Path, custom_id: str, error: BaseException) -> None:
    with path.open("a", encoding="utf-8") as handle:
        record = {"custom_id": custom_id, "status_code": getattr(error, "status_code", None),
                  "error": hide_key(describe_error(error)), "at": utc_now_iso(),
                  **({"never_reached": True} if getattr(error, "never_reached", False) else {})}
        handle.write(json.dumps(record) + "\n")
    print(f"  Failed: {record['error']}", file=sys.stderr)


def in_use(folder: Path) -> bool:
    """Is a command sending this run right now? It then holds a lock (run_experiment.only_one_at_a_time)."""
    handle = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(handle)


# --- for collect-results: same interface as VertexBatchClient ----------------------


class QwenApiClient:
    """Looks up a run that already happened. Job ids are `qwen:<output dir>`."""

    def get_job_status(self, job_id: str, output_uri_prefix: str = "") -> str:
        output_dir = Path(job_id.partition(":")[2])
        if (output_dir / OUTPUT_FILENAME).is_file():
            return "JOB_STATE_SUCCEEDED"
        if in_use(output_dir):
            return "JOB_STATE_RUNNING"
        # Nobody is sending it, so it stopped. Not "finished": the
        # job stays pending in the registry until it is resumed and collected.
        return STOPPED

    def get_batch_job(self, job_id: str) -> str:
        return job_id

    def download_job_output_text(self, batch_job: Any, output_uri_prefix: str | None = None) -> str:
        output_dir = Path(output_uri_prefix or "")
        rejected = output_dir / REJECTED_FILENAME
        if rejected.is_file():
            count = sum(1 for line in rejected.read_text(encoding="utf-8").splitlines() if line.strip())
            print(f"Warning: {count} requests in {output_dir.parent.name} got an error instead of an answer; "
                  f"see {rejected}", file=sys.stderr)
        return (output_dir / OUTPUT_FILENAME).read_text(encoding="utf-8")

    def job_is_finished(self, status: str) -> bool:
        return status == "JOB_STATE_SUCCEEDED"

    def job_succeeded(self, status: str) -> bool:
        return status == "JOB_STATE_SUCCEEDED"
