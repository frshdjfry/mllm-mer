from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from model_config import current_backend, on_own_gpu
from parser import NOT_RECORDED, load_audio_sha256, load_request_metadata_index, parse_output_jsonl_text, save_parsed_results_csv
from registry import mark_job_collected, pending_collection_records, read_registry, update_job_status
from results_table import build_results_table, update_table
from openai_batch import OpenAIBatchClient
from run_experiment import NOT_SENT, find_run_folder, resume_command, save_run_output, save_run_status
from schemas import BatchJobRecord, write_whole
from vertex_batch import VertexBatchClient

RAW_OUTPUT_FILENAME = "raw_output.jsonl"


def run_collect_results(
    registry_path: Path,
    local_artifacts_root: Path,
    project: str | None,
    location: str,
) -> list[str]:
    pending_records = pending_collection_records(registry_path)
    clients: dict[str, object] = {}

    def client_for(backend: str):
        if backend not in clients:
            if backend == "vertex":
                if not project:
                    raise ValueError("--project (or GOOGLE_CLOUD_PROJECT) is needed to collect Vertex jobs.")
                clients[backend] = VertexBatchClient(project=project, location=location)
            elif backend == "openai":
                clients[backend] = OpenAIBatchClient()
            elif backend == "qwen-closed":
                from qwen_api import QwenApiClient

                clients[backend] = QwenApiClient()
            elif on_own_gpu(backend):
                from local_backend import LocalGpuClient

                clients[backend] = LocalGpuClient()
            else:
                raise ValueError(f"the job list names the backend {backend!r}, which this version of the code does not know")
        return clients[backend]

    collected_experiments: list[str] = []
    for record in pending_records:
        try:
            client = client_for(current_backend(record.backend or "vertex"))  # e.g. no key on this computer: the other jobs still count
            if collect_job(record, client, registry_path, local_artifacts_root):
                collected_experiments.append(record.experiment_id)
        except Exception as error:  # noqa: BLE001 - one problem job must not keep the others from being collected
            print(f"Could not collect {record.experiment_id}: {type(error).__name__}: {error}", file=sys.stderr)
    return collected_experiments


def collect_job(record: BatchJobRecord, client: Any, registry_path: Path, local_artifacts_root: Path) -> bool:
    """Fetch the answers of one job, if it has ended. Returns whether there were any."""
    if record.backend in ("", "vertex", "openai"):
        status = client.get_job_status(record.job_id)
    else:
        try:
            status = client.get_job_status(record.job_id, record.output_uri_prefix)
        except (OSError, subprocess.CalledProcessError) as error:
            # e.g. a Slurm job checked on a machine without sacct: skip it, collect the rest.
            print(f"Skipped {record.experiment_id}: could not check its status ({error})", file=sys.stderr)
            return False
    update_job_status(registry_path, record.job_id, status)

    # A run of run-experiment has its own folder; None for the old submit commands.
    experiment_folder = local_artifacts_root / record.experiment_id
    run_folder = find_run_folder(experiment_folder, record.job_id)
    if not client.job_is_finished(status):
        if status == "JOB_STATE_STOPPED":  # a Qwen run that stopped part-way: say so, don't skip silently
            if run_folder:
                save_run_status(run_folder, status)  # still "running" if the window was closed
            how = (f"Resume with:\n  {resume_command(run_folder, registry_path)}" if run_folder else
                   "It was made with the old commands; to resume it, go back to the git tag old-submit-commands.")
            print(f"Not collected: {record.experiment_id} stopped part-way. {how}", file=sys.stderr)
        else:
            print(f"Not finished yet: {record.experiment_id} ({status})", file=sys.stderr)
        return False
    if not run_folder and not (experiment_folder / "request_metadata.csv").is_file():
        raise ValueError(f"the folder of job {record.job_id} is not in {local_artifacts_root}; was it renamed or moved?")

    if run_folder and on_own_gpu(record.backend):  # also for a failed job, which used the GPU too
        save_run_status(run_folder, status, gpu_time=client.gpu_time(record.job_id))

    rejected = client.why_rejected(record.job_id) if record.backend == "openai" else ""
    if rejected:  # no song was processed, so the run counts as not sent
        save_run_status(run_folder, NOT_SENT, error=f"OpenAI rejected the request file: {rejected}")
        mark_job_collected(registry_path, record.job_id, status)
        print(f"Not sent: OpenAI rejected the request file of {run_folder}, so no song was processed. Reason: {rejected}", file=sys.stderr)
        return False

    try:
        output_text = client.download_job_output_text(
            client.get_batch_job(record.job_id), output_uri_prefix=record.output_uri_prefix)
    except (ValueError, FileNotFoundError):  # there is none
        if client.job_succeeded(status):
            raise
        output_text = ""
    if not output_text.strip():
        if client.job_succeeded(status):
            print(f"Not collected: {record.experiment_id} has ended, but its output is empty", file=sys.stderr)
            return False
        if run_folder:
            save_run_status(run_folder, status)
        print(f"No answers: {run_folder or experiment_folder} ended with {status}", file=sys.stderr)
        if run_folder:
            print(update_table(run_folder), file=sys.stderr)
        mark_job_collected(registry_path, record.job_id, status)
        return False

    # A job that expired or was cancelled can still have answered some requests.
    if run_folder:
        print(save_run_output(run_folder, output_text, status), file=sys.stderr)
    else:
        results_dir = experiment_folder / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        write_whole(results_dir / RAW_OUTPUT_FILENAME, output_text)
        write_parsed_results(record, local_artifacts_root, output_text)
    mark_job_collected(registry_path, record.job_id, status)
    return True


def run_rebuild_results(registry_path: Path, local_artifacts_root: Path, only: str | None = None) -> list[str]:
    """Make the results tables again from the saved raw answers, which are only read.

    only: the name of one experiment; without it, all of them. Returns the names of those that now have a table.
    """
    if only is not None and not (local_artifacts_root / only).is_dir():
        raise ValueError(f"No experiment at {local_artifacts_root / only}")
    rebuilt: list[str] = []
    # Experiments made with build-requests: results.csv, with every run in it.
    for path in sorted(local_artifacts_root.glob("*/experiment.json")):
        name = path.parent.name
        if (only is not None and name != only) or not (path.parent / "runs").is_dir():
            continue
        try:
            has_table, summary = build_results_table(path.parent)
        except Exception as error:  # noqa: BLE001 - one problem must not keep the others from being made
            print(f"Could not make the table of {name}: {type(error).__name__}: {error}", file=sys.stderr)
            continue
        print(summary, file=sys.stderr)
        if has_table:
            rebuilt.append(name)
    # Experiments from before 2026-12-18: the older tables, as they were.
    for record in read_registry(registry_path):
        if only is not None and record.experiment_id != only:
            continue
        raw_output_path = local_artifacts_root / record.experiment_id / "results" / RAW_OUTPUT_FILENAME
        if record.result_collected != "true" or not raw_output_path.is_file():
            continue
        write_parsed_results(record, local_artifacts_root, raw_output_path.read_text(encoding="utf-8"))
        rebuilt.append(record.experiment_id)
    return rebuilt


def write_parsed_results(record: BatchJobRecord, local_artifacts_root: Path, output_text: str) -> None:
    experiment_dir = local_artifacts_root / record.experiment_id
    experiment_results_root = local_artifacts_root.parent / "experiment_results"
    experiment_results_root.mkdir(parents=True, exist_ok=True)
    parsed_rows = parse_output_jsonl_text(
        output_text,
        job_id=record.job_id,
        request_metadata_index=load_request_metadata_index(experiment_dir / "request_metadata.csv"),
        submitted_at=record.submitted_at,
        run_columns=run_provenance(record.backend or "vertex", experiment_dir),
        schema_fields=load_schema_fields(experiment_dir / "prompt_instances.json"),
        audio_sha256=load_audio_sha256(experiment_dir / "input_manifest.json"),
    )
    save_parsed_results_csv(parsed_rows, experiment_dir / "results" / "parsed_long.csv")
    save_parsed_results_csv(parsed_rows, experiment_results_root / f"{record.experiment_id}.csv")


def load_schema_fields(path: Path) -> dict[str, list[str]] | None:
    """response_schema field names per prompt_instance_id, from the saved prompt instances."""
    if not path.is_file():
        return None
    instances = json.loads(path.read_text(encoding="utf-8"))
    return {instance["prompt_instance_id"]: list(instance.get("response_schema") or {}) for instance in instances}


def run_provenance(backend: str, experiment_dir: Path) -> dict[str, str]:
    """Run-level columns for the results table, read from the files each backend writes."""
    spec = read_json_if_exists(experiment_dir / "experiment_spec.json")
    info = read_json_if_exists(experiment_dir / "results" / "run_info.json")
    version = info.get("code_version") or spec.get("code_version") or {}
    commit = version.get("commit") or NOT_RECORDED
    if version.get("uncommitted_changes"):
        commit += "+uncommitted"
    if backend == "vertex":
        return {
            "backend": backend,
            "model_served": "",  # read per line from Gemini's modelVersion
            "settings_source": "as sent; Vertex does not report the settings used",
            "code_commit": commit,
            "hardware": "google_hosted",
        }
    if current_backend(backend) == "qwen-closed":
        # A resumed run can mix code versions: then say so, rather than give the last one for every row.
        commits = sorted({qwen_commit(attempt) for attempt in info.get("attempts", [])
                          if attempt.get("answered_this_attempt", 1)})
        if len(commits) > 1:
            commit = f"mixed: {', '.join(commits)}; per answer in raw_output.jsonl (qwen.code_commit)"
        return {
            "backend": backend,
            "model_served": "",  # read per line from the model name Model Studio returned
            "settings_source": "as sent; see raw_output.jsonl (qwen.sent) and results/run_info.json",
            "code_commit": commit,
            "hardware": "alibaba_hosted",
        }
    gpu = info.get("gpu")
    return {
        "backend": backend,
        "model_served": info.get("model") or spec.get("model") or "",
        "settings_source": "effective; see results/run_info.json",
        "code_commit": commit,
        "hardware": "cpu" if gpu == "none" else gpu or NOT_RECORDED,
    }


def qwen_commit(attempt: dict) -> str:
    from qwen_api import commit_label

    return commit_label(attempt.get("code_version") or {})


def read_json_if_exists(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
