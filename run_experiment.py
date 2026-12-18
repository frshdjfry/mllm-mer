"""Send one experiment to one model.

    outputs/experiments/<experiment>/runs/gemini-4-neon__20261218T1500/
        run_info.json          the model's settings, where the audio was, checks, job, dates
        native_requests.jsonl  exactly what was sent
        raw_output.jsonl       the model's answers, added by collect-results

Two steps. prepare_run checks everything and changes nothing. send_run makes the run
folder and sends the requests. The command only sends when it is given --send.

Gemini only for now; Qwen and Music Flamingo follow (refactor C14b).
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import parse_gcs_uri
from formatters import format_request
from model_config import ModelConfig, load_model
from neutral_requests import save_request_lines
from provenance import code_version, sha256_file
from registry import append_registry_record
from schemas import BatchJobRecord, utc_now_iso

RUN_INFO = "run_info.json"
NATIVE_REQUESTS = "native_requests.jsonl"
RAW_OUTPUT = "raw_output.jsonl"
# The folder in the bucket where Gemini's request files go, and where Google writes the answers.
BATCH_FOLDER = "gemini-batch-runs"


@dataclass(frozen=True)
class PreparedRun:
    """A run that passed every check and has not been sent."""

    experiment_folder: Path
    experiment: dict[str, Any]  # experiment.json
    model: ModelConfig
    audio_folder: str  # "" for a text-only experiment
    audio_files_checked: int
    batch_folder: str
    native_requests: list[dict[str, Any]]
    earlier_runs: list[str]  # runs of this experiment with the same model


def prepare_run(
    experiment_id: str, model_key: str, experiments_root: str | Path, client: Any,
    audio_folder: str = "", batch_folder: str = "",
) -> PreparedRun:
    """Check the experiment, the model and the audio, and format the requests. Writes and sends nothing."""
    model = load_model(model_key)
    if model.backend != "vertex":
        raise ValueError(f"run-experiment can only send to Gemini for now, not to {model_key}.")
    folder, experiment, lines = load_experiment(experiment_id, experiments_root)

    if experiment["source_type"] == "audio":
        if not audio_folder:
            raise ValueError("--audio-folder is required: where this model reads the audio (for Gemini, gs://...).")
        if not audio_folder.startswith("gs://"):
            raise ValueError(f"Gemini reads audio from Cloud Storage: --audio-folder must start with gs://, not {audio_folder}")
        batch_folder = batch_folder or f"gs://{parse_gcs_uri(audio_folder)[0]}/{BATCH_FOLDER}"
    else:
        if audio_folder:
            raise ValueError("This experiment has no audio; remove --audio-folder.")
        if not batch_folder:
            raise ValueError("--batch-folder is required without audio: a gs:// folder for the request file and answers.")
    parse_gcs_uri(batch_folder)  # must be a gs:// address

    native_requests = [format_request(line, model, audio_folder) for line in lines]
    checksums = {line["audio"]["path"]: line["audio"]["sha256"] for line in lines if line["audio"]}
    if checksums:
        check_bucket_copy(checksums, experiment["audio_folder"], audio_folder, client)
    return PreparedRun(
        experiment_folder=folder, experiment=experiment, model=model, audio_folder=audio_folder.rstrip("/"),
        audio_files_checked=len(checksums), batch_folder=batch_folder.rstrip("/"), native_requests=native_requests,
        earlier_runs=sorted(path.name for path in (folder / "runs").glob(f"{model.key}__*")),
    )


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
    if problems:
        shown = "\n  ".join(problems[:10]) + (f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else "")
        raise ValueError(f"{len(problems)} of {len(checksums)} audio files failed the check against {bucket_folder}:\n  {shown}")


def describe_run(run: PreparedRun) -> str:
    """What would be sent, to check by eye."""
    counts = run.experiment["counts"]
    lines = [
        f"Experiment: {run.experiment['experiment_id']}",
        f"Model:      {run.model.key}",
        f"Requests:   {len(run.native_requests)} ({counts['songs']} songs, {counts['prompts']} prompts)",
        f"Audio:      {run.audio_files_checked} files in {run.audio_folder}, all the same as your local copies"
        if run.audio_folder else "Audio:      none (text only)",
        f"Settings:   {run.model.settings_sent or 'none'}; everything else is the vendor's default",
    ]
    if not run.model.tested:
        lines.append("Note:       this model has not been tested yet (config/models.yaml); try 2-3 songs first")
    if run.earlier_runs:
        lines.append(f"Note:       already sent to this model: {', '.join(run.earlier_runs)}. Sending again costs again")
    if code_version().get("uncommitted_changes"):
        lines.append("Note:       the code has uncommitted changes, so this run could not be recreated exactly")
    first = json.dumps(run.native_requests[0], indent=2, ensure_ascii=False)
    return "\n".join([*lines, "", "The first request, as sent:", first])


def send_run(
    run: PreparedRun, client: Any, registry_path: Path, project: str = "", location: str = "", now: datetime | None = None,
) -> Path:
    """Make the run folder, send the requests, and add the job to the registry. Returns the run folder."""
    now = now or datetime.now(timezone.utc)
    experiment = run.experiment
    run_id = f"{run.model.key}__{now:%Y%m%dT%H%M}"
    folder = run.experiment_folder / "runs" / run_id
    if folder.exists():
        raise ValueError(f"{folder} already exists. Runs are never overwritten; try again in a minute.")
    folder.mkdir(parents=True)
    native_path = folder / NATIVE_REQUESTS
    save_request_lines(run.native_requests, native_path)
    remote_path = f"{run.batch_folder}/{experiment['experiment_id']}/{run_id}/{NATIVE_REQUESTS}"
    info: dict[str, Any] = {
        "run_id": run_id,
        "experiment_id": experiment["experiment_id"],
        "started_at": now.isoformat(),
        "status": "sending",
        "model": run.model.to_dict(),
        "requests": len(run.native_requests),
        "audio_folder": run.audio_folder or None,
        "audio_check": {
            "files": run.audio_files_checked,
            "method": "local files against the audio list's SHA-256, then the bucket's MD5 against the local files",
        } if run.audio_folder else None,
        "sha256": {"requests.jsonl": experiment["sha256"]["requests.jsonl"], NATIVE_REQUESTS: sha256_file(native_path)},
        "project": project,
        "location": location,
        "code_version": code_version(),
    }
    # Written before sending, so that a run that fails half-way still leaves a record.
    save_json(info, folder / RUN_INFO)
    display_name = f"{experiment['experiment_id']}__{run_id}"
    try:
        client.upload_file(native_path, remote_path)
        job = client.submit_batch_job(
            display_name=display_name,
            model=f"publishers/google/models/{run.model.model_name}",
            input_jsonl_uri=remote_path,
            # Where Google writes the answers when we don't name a place: next to the request file.
            output_uri_prefix=f"{remote_path.removesuffix('.jsonl')}/dest",
        )
    except BaseException as error:
        info.update(status="sending failed", error=f"{type(error).__name__}: {error}")
        save_json(info, folder / RUN_INFO)
        print(f"Sending failed. If the connection was lost, Google may still have received it: look for\n  {display_name}\n"
              f"in the batch jobs of project {project} before sending again.")
        raise
    info.update(status=job.status, job={
        "job_id": job.job_id, "submitted_at": job.submitted_at,
        "input_uri": job.input_jsonl_uri, "output_uri": job.output_uri_prefix,
    })
    save_json(info, folder / RUN_INFO)
    append_registry_record(registry_path, BatchJobRecord(
        experiment_id=experiment["experiment_id"],
        job_id=job.job_id,
        submitted_at=job.submitted_at,
        status=job.status,
        input_jsonl_uri=job.input_jsonl_uri,
        output_uri_prefix=job.output_uri_prefix,
        result_collected="false",
        dataset_id=experiment["dataset_id"],
        model=run.model.key,
        prompt_id=experiment["prompt_id"],
        # "3", or "1,3" when songs differ; the exact number per song is in inputs/.
        trials=",".join(experiment["counts"]["songs_by_trials"]),
        backend=run.model.backend,
    ))
    return folder


# --- collecting ----------------------------------------------------------------


def find_run_folder(experiment_folder: Path, job_id: str) -> Path | None:
    """The run folder of a job, or None for an experiment sent with the old submit commands."""
    for path in sorted((experiment_folder / "runs").glob(f"*/{RUN_INFO}")):
        if read_json(path).get("job", {}).get("job_id") == job_id:
            return path.parent
    return None


def save_run_output(folder: Path, output_text: str, status: str) -> str:
    """Save the raw answers in the run folder. Returns a one-line summary."""
    (folder / RAW_OUTPUT).write_text(output_text, encoding="utf-8")
    responses = [json.loads(line).get("response") or {} for line in output_text.splitlines() if line.strip()]
    answered = sum(1 for response in responses if response.get("candidates"))
    info = read_json(folder / RUN_INFO)
    info.update(
        status=status, collected_at=utc_now_iso(), requests_answered=answered,
        models_served=sorted({response["modelVersion"] for response in responses if response.get("modelVersion")}),
    )
    save_json(info, folder / RUN_INFO)
    missing = info["requests"] - answered
    return (f"{folder / RAW_OUTPUT}: {answered} of {info['requests']} requests answered"
            + (f". WARNING: {missing} without an answer" if missing else ""))


def save_run_status(folder: Path, status: str) -> None:
    save_json({**read_json(folder / RUN_INFO), "status": status}, folder / RUN_INFO)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(content: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
