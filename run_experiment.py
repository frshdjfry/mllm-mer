"""Send one experiment to one model.

    outputs/experiments/<experiment>/runs/gemini-4-neon__20261218T1500/
        run_info.json          the model's settings, where the audio was, checks, job, dates
        native_requests.jsonl  exactly what was sent
        raw_output.jsonl       the model's answers
        machine_info.json      models on our own GPU only: the GPU and software that answered

Two steps. prepare_run checks everything and changes nothing. send_run makes the run
folder and sends the requests. The command only sends when it is given --send.

Gemini answers later, as a batch job: collect-results fetches the answers. Qwen answers
straight away, one request at a time. If a Qwen run stops, resume-run continues it
(prepare_resume, resume_run) without asking again for the answers it already has.

The requests of a finished run that are not ok can be sent once more, unchanged, with
retry-run (prepare_retry, then send_run). The retry is a run folder of its own.

The open models, Flamingo and Qwen3-Omni, run on a GPU of ours: as a Slurm job, whose answers collect-results
registers later, or straight away on this computer. A machine config says which.
"""

from __future__ import annotations

import base64
import contextlib
import csv
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import shlex
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import qwen_api
from answers import model_served
from experiment_files import (
    DEFAULT_ARTIFACTS_ROOT, NATIVE_REQUESTS, PARTIAL_OUTPUT, RAW_OUTPUT, RUN_INFO, load_experiment, only_one_writer, read_json,
    requests_sent, save_json,
)
from formatters import format_request
from local_backend import LocalGpuClient
from model_config import ModelConfig, current_backend, load_model, on_own_gpu
from openai_batch import OpenAIBatchClient, check_size
from neutral_requests import save_request_lines
from provenance import code_version, sha256_file
from registry import append_registry_record, check_registry, mark_job_collected, read_registry, update_job_status
from results_table import INTERRUPTED, SENDING, count_results, is_stopped_retry, read_run, update_table, why_unfinished
from schemas import BatchJobRecord, BatchJobSubmission, utc_now_iso, write_whole
from vertex_batch import VertexBatchClient, parse_gcs_uri

DEFAULT_REGISTRY_PATH = Path("outputs/registry/experiments_registry.csv")

# The folder in the bucket where Gemini's request files go, and where Google writes the answers.
BATCH_FOLDER = "gemini-batch-runs"
REJECTED = qwen_api.REJECTED_FILENAME
SUCCEEDED = "JOB_STATE_SUCCEEDED"
RUNNING = "JOB_STATE_RUNNING"
STOPPED = qwen_api.STOPPED
NOT_SENT = "sending failed"
# Batch jobs only: the connection was lost while the job was being made, so the vendor may have it.
VENDORS = {"vertex": "Google", "openai": "OpenAI"}
MAYBE_SENT = {backend: f"sending failed, but {vendor} may have received it" for backend, vendor in VENDORS.items()}
# GPT only: the ID that OpenAI gave each song, by its path.
UPLOAD_IDS = "upload_ids.json"


@dataclass(frozen=True)
class PreparedRun:
    """A run that passed every check and has not been sent."""

    experiment_folder: Path
    experiment: dict[str, Any]  # experiment.json
    model: ModelConfig
    audio_folder: str  # "" for a text-only experiment
    audio_files_checked: int
    batch_folder: str  # Gemini only
    lines: list[dict[str, Any]]  # requests.jsonl
    native_requests: list[dict[str, Any]]  # the same lines in the model's own format
    earlier_runs: list[str]  # runs of this experiment with the same model
    retry_of: str = ""  # for a retry: the run it belongs to. lines are then only the requests that were not ok
    retried: dict[str, int] = field(default_factory=dict)  # for a retry: how many requests had each label
    never_again: int = 0  # for a retry: how many requests are left out because OpenAI blocked them
    not_received: tuple[str, ...] = ()  # for a retry: earlier retries that the user looked for, and the vendor does not have


def prepare_run(
    experiment_id: str, model_key: str, experiments_root: str | Path, client: Any = None,
    audio_folder: str = "", batch_folder: str = "",
) -> PreparedRun:
    """Check the experiment, the model and the audio, and format the requests. Writes and sends nothing.

    client is the VertexBatchClient, needed for Gemini to look into the bucket.
    """
    model = load_model(model_key)
    folder, experiment, lines = load_experiment(experiment_id, experiments_root)
    if on_own_gpu(model.backend) and experiment["source_type"] != "audio":
        raise ValueError("The models on our own GPU have no text-only experiments yet: not decided (docs/decisions.md, 2026-12-18).")

    if experiment["source_type"] == "audio" and not audio_folder:
        raise ValueError("--audio-folder is required: where this model reads the audio (for Gemini, gs://...).")
    if experiment["source_type"] != "audio" and audio_folder:
        raise ValueError("This experiment has no audio; remove --audio-folder.")
    if model.backend == "vertex":
        if audio_folder and not audio_folder.startswith("gs://"):
            raise ValueError(f"Gemini reads audio from Cloud Storage: --audio-folder must start with gs://, not {audio_folder}")
        if not audio_folder and not batch_folder:
            raise ValueError("--batch-folder is required without audio: a gs:// folder for the request file and answers.")
        batch_folder = batch_folder or f"gs://{parse_gcs_uri(audio_folder)[0]}/{BATCH_FOLDER}"
        parse_gcs_uri(batch_folder)  # must be a gs:// address
        audio_folder = audio_folder.rstrip("/")
    else:
        if batch_folder:
            raise ValueError(f"--batch-folder is only for Gemini, not {model_key}; remove it.")
        if audio_folder.startswith("gs://"):
            raise ValueError(f"{model_key} reads audio from this computer: --audio-folder must be a local folder, not {audio_folder}")
        # The full path, so that a run can be resumed from any folder.
        audio_folder = str(Path(audio_folder).resolve()) if audio_folder else ""

    check_lengths(lines, model)
    native_requests = [format_request(line, model, audio_folder) for line in lines]
    if model.backend == "openai":
        check_size(native_requests)
    checksums = audio_checksums(lines)
    if checksums and model.backend == "vertex":
        check_bucket_copy(checksums, experiment["audio_folder"], audio_folder, client)
    elif checksums:
        check_local_copy(checksums, audio_folder, model)
    return PreparedRun(
        experiment_folder=folder, experiment=experiment, model=model, audio_folder=audio_folder,
        audio_files_checked=len(checksums), batch_folder=batch_folder.rstrip("/"), lines=lines, native_requests=native_requests,
        earlier_runs=sorted(path.name for path in (folder / "runs").glob(f"{model.key}__*")),
    )


def audio_checksums(lines: list[dict[str, Any]]) -> dict[str, str]:
    """Each audio file once, however many requests use it."""
    return {line["audio"]["path"]: line["audio"]["sha256"] for line in lines if line["audio"]}


def check_lengths(lines: list[dict[str, Any]], model: ModelConfig) -> None:
    """No clip may be longer than the model accepts: some models cut the rest off without saying so."""
    limit = model.limits["max_audio_seconds"]
    lengths = {line["audio"]["path"]: line["audio"]["duration_s"] for line in lines if line["audio"]}
    too_long = [f"{path}: {seconds:g} s" for path, seconds in lengths.items() if seconds > limit]
    if too_long:
        raise ValueError(
            f"{len(too_long)} of {len(lengths)} clips are longer than {model.key} accepts ({limit:g} s):\n  {shorten(too_long)}\n"
            "Nothing is cut or left out for you. Build an experiment without these clips, or with shorter versions of them."
        )


def check_local_copy(checksums: dict[str, str], audio_folder: str, model: ModelConfig) -> None:
    """Every audio file must be the one in the audio list, and small enough to send."""
    max_base64_bytes = model.limits.get("max_base64_bytes")
    max_file_bytes = model.limits.get("max_file_bytes")
    problems = []
    for path, sha256 in checksums.items():
        local_path = Path(audio_folder) / path
        if not local_path.is_file():
            problems.append(f"{path}: missing")
            continue
        if sha256_file(local_path) != sha256:
            problems.append(f"{path}: not the file in the audio list")
        if max_file_bytes and local_path.stat().st_size > max_file_bytes:
            problems.append(f"{path}: too large to send ({local_path.stat().st_size} bytes; the limit is {max_file_bytes})")
        encoded_size = 4 * ((local_path.stat().st_size + 2) // 3)  # its length as base64, the form it is sent in
        if max_base64_bytes and encoded_size >= max_base64_bytes:
            problems.append(f"{path}: too large to send ({encoded_size} bytes as base64; the limit is {max_base64_bytes})")
    report_problems(problems, checksums, audio_folder)


def check_bucket_copy(checksums: dict[str, str], local_folder: str, bucket_folder: str, client: Any) -> None:
    """Every audio file in the bucket must be the one the experiment was built from.

    Our checksums are SHA-256, and Cloud Storage only reports MD5. So the local file is
    checked against our SHA-256, and its MD5 is then compared with the bucket's.
    """
    if not Path(local_folder).is_dir():
        raise ValueError(
            f"{local_folder} is not on this computer. The bucket's audio is checked against the folder the experiment "
            "was built from, so run this on the computer where you built it."
        )
    in_bucket = client.list_md5s(bucket_folder)
    problems = []
    for path, sha256 in checksums.items():
        local_path = Path(local_folder) / path
        if not local_path.is_file():
            problems.append(f"{path}: missing from {local_folder}")
            continue
        audio = local_path.read_bytes()
        if hashlib.sha256(audio).hexdigest() != sha256:
            problems.append(f"{path}: the local file was changed after the experiment was built")
        elif path not in in_bucket:
            problems.append(f"{path}: missing from the bucket")
        elif in_bucket[path] is None:
            problems.append(f"{path}: the bucket gives no MD5 for it (uploaded in pieces); upload it again in one piece")
        elif in_bucket[path] != base64.b64encode(hashlib.md5(audio).digest()).decode("ascii"):
            problems.append(f"{path}: the bucket has a different file")
    report_problems(problems, checksums, bucket_folder)


def report_problems(problems: list[str], checksums: dict[str, str], audio_folder: str) -> None:
    if problems:
        raise ValueError(
            f"{len(checksums)} audio files in {audio_folder} were checked, with {len(problems)} problems:\n  {shorten(problems)}")


def shorten(items: list[str]) -> str:
    """The first ten, one per line."""
    return "\n  ".join(items[:10]) + (f"\n  ... and {len(items) - 10} more" if len(items) > 10 else "")


def describe_run(run: PreparedRun) -> str:
    """What would be sent, to check by eye."""
    counts = run.experiment["counts"]
    what = (f"only those that were not ok: {', '.join(f'{count} {label}' for label, count in run.retried.items())}"
            if run.retry_of else f"{counts['songs']} songs, {counts['prompts']} prompts")
    lines = [
        f"Experiment: {run.experiment['experiment_id']}",
        *([f"Retry of:   {run.retry_of}, with the same settings. Each request can be retried once"] if run.retry_of else []),
        f"Model:      {run.model.key}",
        f"Requests:   {len(run.native_requests)} ({what})",
        *([f"Left out:   {run.never_again} that OpenAI blocked, or whose song and prompt it blocked; it does not allow sending those again"]
          if run.never_again else []),
        f"Audio:      {run.audio_files_checked} files in {run.audio_folder}, every file matches its checksum"
        if run.audio_folder else "Audio:      none (text only)",
        f"Settings:   {run.model.settings_sent or 'none'}; everything else is the vendor's default",
    ]
    if run.audio_folder:
        longest = max(line["audio"]["duration_s"] for line in run.lines)
        lines.insert(-1, f"Longest:    {longest:g} s; this model accepts up to {run.model.limits['max_audio_seconds']:g} s")
    if not run.model.tested:
        lines.append("Note:       this model has not been tested yet (config/models.yaml); try 2-3 songs first")
    if run.retry_of and run.model.documented_defaults["temperature"] == "none":
        lines.append("Note:       this model does not answer at random by default, so it will probably answer the same again")
    if run.earlier_runs and not run.retry_of:
        lines.append(f"Note:       already sent to this model: {', '.join(run.earlier_runs)}. Sending again costs again")
    if code_version().get("uncommitted_changes"):
        lines.append("Note:       the code has uncommitted changes, so this run could not be recreated exactly")
    first = json.dumps(run.native_requests[0], indent=2, ensure_ascii=False)
    return "\n".join([*lines, "", "The first request, as sent:", first])


def send_run(
    run: PreparedRun, client: Any, registry_path: Path, project: str = "", location: str = "", now: datetime | None = None,
) -> Path:
    """Make the run folder and send the requests. Returns the run folder.

    client is the VertexBatchClient for Gemini, the OpenAIBatchClient for GPT, the function that calls Qwen (qwen_api.CallFn),
    or the LocalGpuClient for a model on our own GPU.
    Every run is added to the registry, the list of jobs.
    """
    check_registry(registry_path)
    with contextlib.ExitStack() as locks:
        folder, lock = make_run_folder(run, now or datetime.now(timezone.utc), project, location, locks)
        if run.model.backend == "qwen-closed":
            ask_qwen(folder, run.lines, run.model, run.audio_folder, client, registry_path, run.experiment)
        elif on_own_gpu(run.model.backend):
            client.run_lock = lock
            start_on_gpu(folder, run.model, client, registry_path, run.experiment)
        else:
            send_batch_job(folder, run, client, registry_path)
    return folder


def make_run_folder(
    run: PreparedRun, now: datetime, project: str, location: str, locks: contextlib.ExitStack,
) -> tuple[Path, int | None]:
    """The folder with everything about the run, written before sending, so that a run that fails half-way still leaves a record.

    Also returns the lock on it, which locks holds until the run was sent. A run that is still "sending"
    without a lock was killed. For Qwen there is none: ask_qwen takes it.
    """
    experiment = run.experiment
    run_id = f"{run.model.key}__{now:%Y%m%dT%H%M}"
    folder = run.experiment_folder / "runs" / run_id
    with only_one_writer(run.experiment_folder):
        if folder.exists():
            raise ValueError(f"{folder} already exists. Runs are never overwritten; try again in a minute.")
        if run.retry_of:
            check_still_to_retry(run)
        folder.mkdir(parents=True)
        # Before run_info.json, so that no other command sees this run without its lock.
        lock = None if run.model.backend == "qwen-closed" else locks.enter_context(only_one_at_a_time(folder))
        native_path = folder / NATIVE_REQUESTS
        save_request_lines(run.native_requests, native_path)
        info: dict[str, Any] = {
            "run_id": run_id,
            "experiment_id": experiment["experiment_id"],
            **({"retry_of": run.retry_of} if run.retry_of else {}),
            "started_at": now.isoformat(),
            "status": SENDING,
            "model": run.model.to_dict(),
            "requests": len(run.native_requests),
            "audio_folder": run.audio_folder or None,
            "audio_check": {
                "files": run.audio_files_checked,
                "method": "local files against the audio list's SHA-256, then the bucket's MD5 against the local files"
                if run.model.backend == "vertex" else "files against the audio list's SHA-256",
            } if run.audio_folder else None,
            "sha256": {"requests.jsonl": experiment["sha256"]["requests.jsonl"], NATIVE_REQUESTS: sha256_file(native_path)},
            "code_version": code_version(),
        }
        if run.model.backend == "vertex":
            info.update(project=project, location=location)
        save_json(info, folder / RUN_INFO)
    return folder, lock


def send_batch_job(
    folder: Path, run: PreparedRun, client: VertexBatchClient | OpenAIBatchClient, registry_path: Path,
) -> None:
    """Upload what the job needs, and make the job at Google or OpenAI."""
    info = read_json(folder / RUN_INFO)
    name = f"{info['experiment_id']}__{folder.name}"
    if run.model.backend == "vertex":
        upload = upload_to_google
    else:
        upload = upload_to_openai
    asked = False
    try:
        make_job = upload(folder, run, client, name)
        asked = True
        job = make_job()
    except BaseException as error:
        maybe_sent = asked and not refused_by_vendor(error)
        info.update(status=MAYBE_SENT[run.model.backend] if maybe_sent else NOT_SENT, error=f"{type(error).__name__}: {error}")
        save_json(info, folder / RUN_INFO)
        if maybe_sent:
            print(f"Sending failed, but {VENDORS[run.model.backend]} may still have received it: look for\n  {name}\n"
                  f"{where_listed(info)} before sending again.")
        raise
    info.update(status=job.status, job={
        "job_id": job.job_id, "submitted_at": job.submitted_at,
        "input_uri": job.input_jsonl_uri, "output_uri": job.output_uri_prefix,
    })
    save_json(info, folder / RUN_INFO)
    list_sent_job(registry_path, registry_record(run.experiment, run.model, info))


def where_listed(info: dict[str, Any]) -> str:
    """Where the user can see whether the vendor has this run's job."""
    if info["model"]["backend"] == "vertex":
        return f"in the batch jobs of project {info.get('project')}"
    return "in OpenAI's list of batches, where it is the job's \"run\""


def upload_to_google(folder: Path, run: PreparedRun, client: VertexBatchClient, name: str) -> Callable[[], BatchJobSubmission]:
    """Upload the request file; the songs are in the bucket already. Returns the function that makes the job."""
    remote_path = f"{run.batch_folder}/{run.experiment['experiment_id']}/{folder.name}/{NATIVE_REQUESTS}"
    client.upload_file(folder / NATIVE_REQUESTS, remote_path)
    return lambda: client.submit_batch_job(
        display_name=name,
        model=f"publishers/google/models/{run.model.model_name}",
        input_jsonl_uri=remote_path,
        # Where Google writes the answers when we don't name a place: next to the request file.
        output_uri_prefix=f"{remote_path.removesuffix('.jsonl')}/dest",
    )


def upload_to_openai(folder: Path, run: PreparedRun, client: OpenAIBatchClient, name: str) -> Callable[[], BatchJobSubmission]:
    """Upload each song once, then the request file with their IDs in it. Returns the function that makes the job."""
    checksums = audio_checksums(run.lines)
    upload_ids: dict[str, str] = {}
    for number, (path, sha256) in enumerate(checksums.items(), start=1):
        upload_ids[path] = client.upload_audio(Path(run.audio_folder) / path, sha256)
        if number % 25 == 0 or number == len(checksums):
            print(f"Uploaded {number} of {len(checksums)} songs", flush=True)
    save_json(upload_ids, folder / UPLOAD_IDS)
    requests = [format_request(line, run.model, run.audio_folder, upload_ids=upload_ids) for line in run.lines]
    input_file_id = client.upload_requests(requests)
    return lambda: client.submit_batch_job(name, input_file_id)


def refused_by_vendor(error: BaseException) -> bool:
    """Did Google or OpenAI answer that it did not make the job? Not for 408 and 499: those say that it took too long or was cancelled."""
    code = getattr(error, "status_code", None) or getattr(error, "code", None)  # OpenAI's; Google's
    return isinstance(code, int) and 400 <= code < 500 and code not in (408, 499)


def registry_record(experiment: dict[str, Any], model: ModelConfig, info: dict[str, Any]) -> BatchJobRecord:
    return BatchJobRecord(
        experiment_id=experiment["experiment_id"],
        job_id=info["job"]["job_id"],
        submitted_at=info["job"]["submitted_at"],
        status=info["status"],
        input_jsonl_uri=info["job"]["input_uri"],
        output_uri_prefix=info["job"]["output_uri"],
        result_collected="false",
        dataset_id=experiment["dataset_id"],
        model=model.key,
        prompt_id=experiment["prompt_id"],
        # "3", or "1,3" when songs differ; the exact number per song is in inputs/.
        trials=",".join(experiment["counts"]["songs_by_trials"]),
        backend=model.backend,
    )


def list_sent_job(registry_path: Path, record: BatchJobRecord) -> None:
    """Add a job that was already sent to the job list. If that fails, it must not look unsent."""
    try:
        append_registry_record(registry_path, record)
    except Exception as error:
        row = io.StringIO()
        csv.writer(row, lineterminator="").writerow(record.__dict__.values())
        raise RunStopped(
            f"The job WAS sent (job ID {record.job_id}), but could not be added to the job list {registry_path}: {error}\n"
            f"Do not send it again. Add this line at the end of the list, so that collect-results finds it:\n{row.getvalue()}"
        ) from error


class NothingSent(Exception):
    """No request of a retry reached Qwen."""


class RunStopped(Exception):
    """A run stopped part-way. The message says what is saved and what to do next."""


# --- the open models: on a GPU of ours ---------------------------------------------


def start_on_gpu(
    folder: Path, model: ModelConfig, client: LocalGpuClient, registry_path: Path, experiment: dict[str, Any],
) -> None:
    """Submit the run as a Slurm job, or run it here and wait, as the machine config says."""
    info = read_json(folder / RUN_INFO)
    info["machine_config"] = client.machine
    save_json(info, folder / RUN_INFO)
    try:
        job = client.submit_batch_job(
            display_name=f"{experiment['experiment_id']}__{folder.name}", model=model.key,
            input_jsonl_uri=str((folder / NATIVE_REQUESTS).resolve()), output_uri_prefix=str(folder.resolve()),
        )
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt) and client.launcher == "local":  # it was already answering
            info["status"] = INTERRUPTED
            save_json(info, folder / RUN_INFO)
            if info.get("retry_of"):
                update_table(folder)  # with the answers so far
            raise RunStopped(
                f"The run was interrupted (Ctrl-C). {count_answers(folder / PARTIAL_OUTPUT)} of {info['requests']} answers are in "
                f"{folder / PARTIAL_OUTPUT}.\nA run on our own GPU cannot be continued; {next_step(info)}"
            ) from error
        info.update(status=NOT_SENT, error=f"{type(error).__name__}: {error}")
        save_json(info, folder / RUN_INFO)
        if isinstance(error, subprocess.CalledProcessError):  # sbatch explains itself on stderr
            raise ValueError(f"Slurm refused the job: {(error.stderr or '').strip() or error}") from error
        raise
    info.update(status=job.status, job={
        "job_id": job.job_id, "submitted_at": job.submitted_at,
        "input_uri": job.input_jsonl_uri, "output_uri": job.output_uri_prefix,
    })
    save_json(info, folder / RUN_INFO)
    list_sent_job(registry_path, registry_record(experiment, model, info))
    if client.launcher == "slurm":
        return
    # It ran here and has ended, so there is nothing for collect-results to wait for.
    save_run_status(folder, job.status, gpu_time=client.gpu_time(job.job_id))
    if job.status == SUCCEEDED:
        save_run_output(folder, (folder / RAW_OUTPUT).read_text(encoding="utf-8"), SUCCEEDED)
    mark_job_collected(registry_path, job.job_id, job.status)
    if job.status != SUCCEEDED:
        update_table(folder)
        raise RunStopped(f"The run failed after {count_answers(folder / PARTIAL_OUTPUT)} of {info['requests']} answers. "
                         f"The reason is in {folder / 'run_failed.txt'}. Then {next_step(info)}")


def next_step(info: dict[str, Any]) -> str:
    """After a run on our own GPU that stopped."""
    if info.get("retry_of"):
        return f"use retry-run on {info['retry_of']} again for the requests without an answer."
    return "start again with run-experiment."


# --- Qwen: asking one by one, and resuming ---------------------------------------


def ask_qwen(
    folder: Path, lines: list[dict[str, Any]], model: ModelConfig, audio_folder: str, call: qwen_api.CallFn,
    registry_path: Path, experiment: dict[str, Any],
) -> None:
    """Send every request of a run that was not asked yet. For a new run, that is all of them.

    Each answer is saved as it arrives. If anything stops the run, including Ctrl-C, that
    is recorded in run_info.json and the registry, and RunStopped is raised.
    """
    with only_one_at_a_time(folder):
        if (folder / RAW_OUTPUT).exists():
            raise ValueError(f"{folder} is finished; there is nothing left to send.")
        info = read_json(folder / RUN_INFO)
        answered, cut_off = qwen_api.answered_ids(folder / PARTIAL_OUTPUT)
        done = answered | qwen_api.failed_ids(folder / REJECTED)
        waiting = {line["request_id"]: line for line in lines if line["request_id"] not in done}
        attempt: dict[str, Any] = {
            "started_at": utc_now_iso(), "host": platform.node(), "python": sys.version.split()[0],
            "code_version": code_version(), "openai_sdk": openai_version(), "base_url": qwen_base_url(),
            "already_answered": len(answered),
            # The last line was only half written when the run stopped; that request is sent again.
            **({"dropped_incomplete_last_line": True} if cut_off else {}),
        }
        info.setdefault("job", {
            "job_id": f"qwen:{folder.resolve()}", "submitted_at": attempt["started_at"],
            "input_uri": str((folder / NATIVE_REQUESTS).resolve()), "output_uri": str(folder.resolve()),
        })
        info.setdefault("attempts", []).append(attempt)
        info["status"] = "running"
        save_json(info, folder / RUN_INFO)
        # Listed before the first request, so the run can be found even if the window is closed.
        job_id = info["job"]["job_id"]
        if any(record.job_id == job_id for record in read_registry(registry_path)):
            update_job_status(registry_path, job_id, RUNNING)
        else:
            append_registry_record(registry_path, registry_record(experiment, model, {**info, "status": RUNNING}))

        numbers = {request_id: number for number, request_id in enumerate(waiting, start=1)}

        def arguments(request_id: str) -> dict[str, Any]:
            print(f"Request {numbers[request_id]} of {len(waiting)}: {request_id}", file=sys.stderr)
            return format_request(waiting[request_id], model, audio_folder, include_audio=True)["chat_kwargs"]

        try:
            qwen_api.answer_requests(list(waiting), arguments, folder / PARTIAL_OUTPUT, folder / REJECTED, call, attempt)
            if never_started(folder, info):
                raise NothingSent("there was no connection to Qwen")
            os.replace(folder / PARTIAL_OUTPUT, folder / RAW_OUTPUT)
            attempt["finished_at"] = utc_now_iso()
            info["status"] = SUCCEEDED
        except BaseException as error:  # Ctrl-C included: the answers so far were paid for and must stay findable
            attempt.update(stopped_at=utc_now_iso(), error=qwen_api.hide_key(f"{traceback.format_exc()}{qwen_api.describe_error(error)}"))
            not_sent = isinstance(error, (NothingSent, qwen_api.TooManyFailures)) and never_started(folder, info)
            info["status"] = NOT_SENT if not_sent else STOPPED
            reason = "interrupted (Ctrl-C)" if isinstance(error, KeyboardInterrupt) else qwen_api.hide_key(qwen_api.describe_error(error))
            if not_sent:
                raise RunStopped(
                    f"Nothing was sent: no request reached Qwen.\n{reason}\n"
                    f"This does not count as the one retry. When there is a connection, use retry-run on {info['retry_of']} again."
                ) from error
            raise RunStopped(
                f"The run stopped: {reason}\n{count_answers(folder / PARTIAL_OUTPUT)} of {len(lines)} answers are "
                f"saved in {folder}. Continue with:\n  {resume_command(folder, registry_path)}"
            ) from error
        finally:
            save_json(info, folder / RUN_INFO)
            try:
                if info["status"] == NOT_SENT:
                    mark_job_collected(registry_path, job_id, NOT_SENT)  # there is nothing to fetch or to resume
                else:
                    update_job_status(registry_path, job_id, info["status"])
            except (OSError, ValueError) as error:  # must not hide how the run itself ended
                print(f"Warning: the job list could not be updated: {error}", file=sys.stderr)
        save_run_output(folder, (folder / RAW_OUTPUT).read_text(encoding="utf-8"), SUCCEEDED)
        mark_job_collected(registry_path, job_id, SUCCEEDED)  # nothing left to fetch


def never_started(folder: Path, info: dict[str, Any]) -> bool:
    """Is this a retry of which no request reached Qwen? Then it does not count (docs/decisions.md, 2026-12-20).

    Only in its first attempt: if it was stopped before, a request may have been on its way.
    """
    return (bool(info.get("retry_of")) and len(info["attempts"]) == 1
            and qwen_api.nothing_reached_qwen(folder / PARTIAL_OUTPUT, folder / REJECTED))


def openai_version() -> str:
    try:
        return importlib.metadata.version("openai")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def qwen_base_url() -> str:
    """The address Qwen is called at, for the record; never the key."""
    return os.environ.get("QWEN_BASE_URL") or qwen_api.load_env_file().get("QWEN_BASE_URL", "")


@contextlib.contextmanager
def only_one_at_a_time(folder: Path) -> Iterator[int]:
    """Refuse to work on a run that another window is still sending: every request would be paid for twice.

    The lock belongs to this process, so it is also freed when the process is killed. qwen_api.in_use looks if there is one.
    """
    handle = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle
    except BlockingIOError:
        raise ValueError(f"{folder} is still running in another window.") from None
    finally:
        os.close(handle)


@dataclass(frozen=True)
class PreparedResume:
    """A stopped run that can continue."""

    folder: Path
    experiment: dict[str, Any]
    model: ModelConfig  # as it was when the run started
    audio_folder: str
    lines: list[dict[str, Any]]
    answered: int
    failed: int


def prepare_resume(experiment_id: str, run_id: str, experiments_root: str | Path) -> PreparedResume:
    """Check that a stopped run can continue exactly as it started. Writes and sends nothing.

    The model's settings and the audio folder come from run_info.json, not from today's
    config/models.yaml, so one run never mixes two settings.
    """
    folder, info, experiment, lines = load_run(experiment_id, run_id, experiments_root)
    model = ModelConfig(**info["model"])
    if model.backend != "qwen-closed":
        raise ValueError("Only runs on Qwen's paid API can be resumed. For Gemini and GPT, use collect-results; for a model on our own GPU, start a new run.")
    if (folder / RAW_OUTPUT).exists():
        raise ValueError(f"{folder} is finished; there is nothing left to send.")
    if info["status"] == NOT_SENT:
        raise ValueError(f"No request of {run_id} reached Qwen, so there is nothing to resume. Use retry-run on {info['retry_of']} again.")
    audio_folder = info["audio_folder"] or ""
    format_as_sent(folder, info, lines, model, audio_folder)
    checksums = audio_checksums(lines)
    if checksums:
        check_local_copy(checksums, audio_folder, model)
    return PreparedResume(folder=folder, experiment=experiment, model=model, audio_folder=audio_folder, lines=lines,
                          answered=count_answers(folder / PARTIAL_OUTPUT), failed=len(qwen_api.failed_ids(folder / REJECTED)))


def load_run(experiment_id: str, run_id: str, experiments_root: str | Path) -> tuple[Path, dict, dict, list[dict[str, Any]]]:
    """A run's folder, its run_info.json, its experiment, and the requests it was sent."""
    experiment_folder, experiment, lines = load_experiment(experiment_id, experiments_root)
    folder = experiment_folder / "runs" / run_id
    if not run_id or not (folder / RUN_INFO).is_file():
        raise ValueError(f"No run at {folder}")
    info = read_json(folder / RUN_INFO)
    info["model"]["backend"] = current_backend(info["model"]["backend"])
    return folder, info, experiment, requests_sent(folder, info, lines)


def format_as_sent(
    folder: Path, info: dict[str, Any], lines: list[dict[str, Any]], model: ModelConfig, audio_folder: str,
) -> list[dict[str, Any]]:
    """These requests in the model's own format, if that is still exactly what the run was sent."""
    with (folder / NATIVE_REQUESTS).open(encoding="utf-8") as handle:
        sent = {request["custom_id"]: request for request in map(json.loads, handle)}
    native_requests = [format_request(line, model, audio_folder) for line in lines]
    if native_requests != [sent.get(line["request_id"]) for line in lines]:
        raise ValueError(
            f"The code now writes these requests differently from when the run started, and one run must not mix the two. "
            f"Go back to commit {info['code_version'].get('commit')} to continue, or start a new run."
        )
    return native_requests


def count_answers(partial_path: Path) -> int:
    """Complete answers so far. Only looks; qwen_api.answered_ids also removes a half-written last line."""
    if not partial_path.is_file():
        return 0
    count = 0
    for line in partial_path.read_text(encoding="utf-8").split("\n"):
        with contextlib.suppress(json.JSONDecodeError):
            json.loads(line)
            count += 1
    return count


def describe_resume(run: PreparedResume) -> str:
    return "\n".join([
        f"Run:        {run.folder}",
        f"Model:      {run.model.key}, with the settings the run started with",
        f"Answered:   {run.answered} of {len(run.lines)}; these are kept and not sent again",
        f"Failed:     {run.failed}; noted in {REJECTED}, and not sent again by resume-run",
        f"To send:    {len(run.lines) - run.answered - run.failed}",
    ])


def resume_run(run: PreparedResume, call: qwen_api.CallFn, registry_path: Path) -> Path:
    check_registry(registry_path)
    ask_qwen(run.folder, run.lines, run.model, run.audio_folder, call, registry_path, run.experiment)
    return run.folder


# --- retrying: once, only what was not ok, and unchanged (docs/decisions.md, 2026-12-20) ---


def prepare_retry(
    experiment_id: str, run_id: str, experiments_root: str | Path, client: Any = None, not_received: Sequence[str] = (),
) -> PreparedRun:
    """The requests of a finished run that are not ok, ready for send_run. Writes and sends nothing.

    Everything comes from the run's own record: the settings, the audio folder and the bucket.
    client is the VertexBatchClient, needed for Gemini to look into the bucket.
    not_received: earlier retries that may have been sent, but that the user looked for and did not find at Google or OpenAI.
    """
    folder, info, experiment, lines = load_run(experiment_id, run_id, experiments_root)
    if info.get("retry_of"):
        raise ValueError(f"{run_id} is itself the retry of {info['retry_of']}. A request is retried once at most.")
    unfinished = why_unfinished(folder, info)
    if unfinished:
        raise ValueError(f"Only a run that has ended can be retried. {run_id}: {unfinished}")
    already_retried = check_earlier_retries(folder, lines, not_received)
    answers = read_run(folder, info, lines)
    not_ok = count_results(answers)["requests_not_ok"]
    if not not_ok:
        raise ValueError(f"Every request of {run_id} is ok; there is nothing to retry.")
    # OpenAI's rule is about the input, so the other trials of a blocked request are not sent again either.
    blocked = {what_is_asked(line) for line in lines if answers.by_request[line["request_id"]].never_again}
    never_again = {line["request_id"] for line in lines if what_is_asked(line) in blocked}
    to_send = {label: [request_id for request_id in ids if request_id not in already_retried | never_again] for label, ids in not_ok.items()}
    retried = {label: len(ids) for label, ids in to_send.items() if ids}
    if not retried:
        raise ValueError(
            f"Nothing of {run_id} can be retried: OpenAI blocked these songs with this prompt, and does not allow sending them again."
            if never_again else
            f"Every request of {run_id} that is not ok was already retried. A request is retried once at most.")
    left_out = sum(request_id in never_again for ids in not_ok.values() for request_id in ids)
    lines = [line for line in lines if any(line["request_id"] in ids for ids in to_send.values())]

    model = ModelConfig(**info["model"])
    audio_folder = info["audio_folder"] or ""
    native_requests = format_as_sent(folder, info, lines, model, audio_folder)
    checksums = audio_checksums(lines)
    if checksums and model.backend == "vertex":
        check_bucket_copy(checksums, experiment["audio_folder"], audio_folder, client)
    elif checksums:
        check_local_copy(checksums, audio_folder, model)
    batch_folder = info["job"]["input_uri"].removesuffix(f"/{experiment_id}/{run_id}/{NATIVE_REQUESTS}") if model.backend == "vertex" else ""
    return PreparedRun(
        experiment_folder=folder.parent.parent, experiment=experiment, model=model, audio_folder=audio_folder,
        audio_files_checked=len(checksums), batch_folder=batch_folder, lines=lines, native_requests=native_requests,
        earlier_runs=[run_id], retry_of=run_id, retried=retried,
        never_again=left_out, not_received=tuple(not_received),
    )


def what_is_asked(line: dict[str, Any]) -> tuple[Any, str]:
    """The song and the prompt, which are the same for every trial. Text-only songs have no audio, so not by its checksum."""
    return line["file_id"], line["prompt_instance_id"]


def check_earlier_retries(folder: Path, lines: list[dict[str, Any]], not_received: Sequence[str]) -> set[str]:
    """The requests of this run that a stopped retry already answered. ValueError if another retry is not allowed."""
    answered: set[str] = set()
    uncertain = []
    for path in sorted(folder.parent.glob(f"*/{RUN_INFO}")):
        retry, info = path.parent, read_json(path)
        if info.get("retry_of") != folder.name or info["status"] == NOT_SENT:
            continue
        if is_stopped_retry(retry, info):
            answered |= read_run(retry, info, lines).by_request.keys()
        elif maybe_received(retry, info):
            uncertain.append((retry.name, info))
        else:
            raise ValueError(f"{folder.name} was already retried, in {retry.name} ({info['status']}). A request is retried once at most.")
    to_look_for = [(name, info) for name, info in uncertain if name not in not_received]
    if to_look_for:
        vendor = VENDORS[to_look_for[0][1]["model"]["backend"]]
        raise ValueError(
            f"{vendor} may have received an earlier retry of {folder.name}, although its sending did not end well. Look for\n"
            + "".join(f"  {info['experiment_id']}__{name}\n" for name, info in to_look_for)
            + f"{where_listed(to_look_for[0][1])}. If one is there, it was the one retry. "
            f"If none is, add this to the command:\n  --not-received {' '.join(name for name, _ in uncertain)}"
        )
    return answered


def maybe_received(retry: Path, info: dict[str, Any]) -> bool:
    """Was this Gemini or GPT retry stopped before we knew whether the vendor has it?"""
    return info["status"] in MAYBE_SENT.values() or (
        info["status"] == SENDING and info["model"]["backend"] in VENDORS and not qwen_api.in_use(retry))


def check_still_to_retry(run: PreparedRun) -> None:
    """Again, just before sending: another window may have sent the same retry while this one was checking the audio."""
    answered = check_earlier_retries(run.experiment_folder / "runs" / run.retry_of, run.lines, run.not_received)
    if answered:
        raise ValueError(f"Another retry of {run.retry_of} has answered some of these requests by now. Nothing was sent; use retry-run again.")


def resume_command(folder: Path, registry_path: Path) -> str:
    command = ["python", "cli.py", "resume-run", "--experiment", folder.parent.parent.name, "--run", folder.name, "--send"]
    for option, path, usual in (("--artifacts-root", folder.parents[2], DEFAULT_ARTIFACTS_ROOT),
                                ("--registry-path", registry_path, DEFAULT_REGISTRY_PATH)):
        if path.resolve() != usual.resolve():
            command += [option, str(path.resolve())]
    return shlex.join(command)


# --- collecting ----------------------------------------------------------------


def find_run_folder(experiment_folder: Path, job_id: str) -> Path | None:
    """The run folder of a job, or None for an experiment sent with the old submit commands."""
    for path in sorted((experiment_folder / "runs").glob(f"*/{RUN_INFO}")):
        if read_json(path).get("job", {}).get("job_id") == job_id:
            return path.parent
    return None


def save_run_output(folder: Path, output_text: str, status: str) -> str:
    """Save the raw answers in the run folder, and make the results table. Returns a short summary."""
    raw_output = folder / RAW_OUTPUT
    # The answers of Qwen's paid API and of our own GPU are already there, and may be the only copy: leave those alone.
    if not raw_output.is_file() or raw_output.read_text(encoding="utf-8") != output_text:
        write_whole(raw_output, output_text)
    # Only "\n" ends a line: splitlines() would also split at rare characters inside an answer.
    responses = [json.loads(line).get("response") or {} for line in output_text.split("\n") if line.strip()]
    with only_one_writer(folder.parent.parent):  # another run may be making the table, which adds to run_info.json
        save_json({
            **read_json(folder / RUN_INFO), "status": status, "collected_at": utc_now_iso(),
            "models_served": sorted({name for name in map(model_served, responses) if name}),
        }, folder / RUN_INFO)
    return update_table(folder)


def save_run_status(folder: Path, status: str, **others: Any) -> None:
    save_json({**read_json(folder / RUN_INFO), "status": status, **others}, folder / RUN_INFO)
