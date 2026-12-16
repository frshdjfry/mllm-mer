from __future__ import annotations

import json
import time
from pathlib import Path

from datasets import (
    build_input_manifest,
    dataset_id_from_csv_path,
    dataset_id_from_gcs_uri,
    dataset_id_from_local_dir,
    list_audio_records,
    list_local_audio_records,
    load_text_records,
    save_input_manifest,
)
from provenance import code_version
from prompts import expand_prompt_instances, load_prompt_spec, save_prompt_instances
from registry import append_registry_record
from request_builder import build_requests, save_request_metadata_csv, save_requests_jsonl
from schemas import BatchJobRecord, ExperimentSpec, InputRecord, utc_now_iso
from vertex_batch import VertexBatchClient

BACKENDS = ("vertex", "music-flamingo", "qwen", "gpt")


def run_submit_experiment(
    dataset_uri: str,
    prompt_spec_path: str,
    model: str,
    trials: int,
    output_uri_prefix: str,
    registry_path: Path,
    local_artifacts_root: Path,
    project: str,
    location: str,
    temperature: float = 1.0,
    base_seed: int | None = None,
    top_p: float | None = None,
) -> str:
    input_records = list_audio_records(dataset_uri)
    dataset_id = dataset_id_from_gcs_uri(dataset_uri)
    return run_submit_common(
        input_source=dataset_uri,
        dataset_id=dataset_id,
        input_records=input_records,
        prompt_spec_path=prompt_spec_path,
        model=model,
        trials=trials,
        output_uri_prefix=output_uri_prefix,
        registry_path=registry_path,
        local_artifacts_root=local_artifacts_root,
        project=project,
        location=location,
        temperature=temperature,
        base_seed=base_seed,
        top_p=top_p,
    )


def run_submit_local_experiment(
    dataset_dir: str,
    prompt_spec_path: str,
    trials: int,
    registry_path: Path,
    local_artifacts_root: Path,
    backend_config: str,
    launcher: str,
    temperature: float = 1.0,
    base_seed: int | None = None,
    top_p: float | None = None,
) -> str:
    from local_backend import LocalGpuClient
    from music_flamingo import load_config, model_label

    input_records = list_local_audio_records(dataset_dir)
    return run_submit_common(
        input_source=str(Path(dataset_dir).resolve()),
        dataset_id=dataset_id_from_local_dir(dataset_dir),
        input_records=input_records,
        prompt_spec_path=prompt_spec_path,
        model=model_label(load_config(backend_config)),
        trials=trials,
        output_uri_prefix="",
        registry_path=registry_path,
        local_artifacts_root=local_artifacts_root,
        project="",
        location="",
        temperature=temperature,
        base_seed=base_seed,
        top_p=top_p,
        backend="music-flamingo",
        client=LocalGpuClient(backend_config, launcher),
    )


def run_submit_qwen_experiment(
    dataset_dir: str,
    prompt_spec_path: str,
    model: str,
    trials: int,
    registry_path: Path,
    local_artifacts_root: Path,
    temperature: float = 1.0,
    base_seed: int | None = None,
    top_p: float | None = None,
    client=None,
) -> str:
    """Qwen Omni through Model Studio: local audio, sent inline; runs now, in this process."""
    from qwen_api import QwenApiClient

    input_records = list_local_audio_records(dataset_dir)
    return run_submit_common(
        input_source=str(Path(dataset_dir).resolve()),
        dataset_id=dataset_id_from_local_dir(dataset_dir),
        input_records=input_records,
        prompt_spec_path=prompt_spec_path,
        model=model,
        trials=trials,
        output_uri_prefix="",
        registry_path=registry_path,
        local_artifacts_root=local_artifacts_root,
        project="",
        location="",
        temperature=temperature,
        base_seed=base_seed,
        top_p=top_p,
        backend="qwen",
        client=client or QwenApiClient(),
    )


def run_submit_gpt_experiment(
    dataset_dir: str,
    prompt_spec_path: str,
    model: str,
    trials: int,
    registry_path: Path,
    local_artifacts_root: Path,
    temperature: float = 1.0,
    base_seed: int | None = None,
    top_p: float | None = None,
    client=None,
) -> str:
    """GPT-6.3 Astra through the OpenAI Responses API: local audio, sent inline; runs now, in this process."""
    from gpt_api import GptApiClient

    input_records = list_local_audio_records(dataset_dir)
    return run_submit_common(
        input_source=str(Path(dataset_dir).resolve()),
        dataset_id=dataset_id_from_local_dir(dataset_dir),
        input_records=input_records,
        prompt_spec_path=prompt_spec_path,
        model=model,
        trials=trials,
        output_uri_prefix="",
        registry_path=registry_path,
        local_artifacts_root=local_artifacts_root,
        project="",
        location="",
        temperature=temperature,
        base_seed=base_seed,
        top_p=top_p,
        backend="gpt",
        client=client or GptApiClient(),
    )


def run_submit_text_experiment(
    input_csv: str,
    prompt_spec_path: str,
    model: str,
    trials: int,
    output_uri_prefix: str,
    registry_path: Path,
    local_artifacts_root: Path,
    project: str,
    location: str,
    temperature: float = 1.0,
    base_seed: int | None = None,
    top_p: float | None = None,
) -> str:
    input_records = load_text_records(input_csv)
    dataset_id = dataset_id_from_csv_path(input_csv)
    return run_submit_common(
        input_source=str(Path(input_csv).resolve()),
        dataset_id=dataset_id,
        input_records=input_records,
        prompt_spec_path=prompt_spec_path,
        model=model,
        trials=trials,
        output_uri_prefix=output_uri_prefix,
        registry_path=registry_path,
        local_artifacts_root=local_artifacts_root,
        project=project,
        location=location,
        temperature=temperature,
        base_seed=base_seed,
        top_p=top_p,
    )


def run_submit_common(
    input_source: str,
    dataset_id: str,
    input_records: list[InputRecord],
    prompt_spec_path: str,
    model: str,
    trials: int,
    output_uri_prefix: str,
    registry_path: Path,
    local_artifacts_root: Path,
    project: str,
    location: str,
    temperature: float = 1.0,
    base_seed: int | None = None,
    top_p: float | None = None,
    backend: str = "vertex",
    client=None,
) -> str:
    if trials < 1:
        raise ValueError("Trials must be at least 1.")
    if not input_records:
        raise ValueError(f"No input records found for {input_source}")

    if client is None:
        client = VertexBatchClient(project=project, location=location)
    prompt_spec = load_prompt_spec(prompt_spec_path)
    prompt_instances = expand_prompt_instances(prompt_spec)
    experiment_id = build_experiment_id(dataset_id=dataset_id, prompt_id=prompt_spec.prompt_id)
    experiment_dir = local_artifacts_root / experiment_id
    results_dir = experiment_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_input_manifest(input_source=input_source, records=input_records, dataset_id=dataset_id)
    save_input_manifest(manifest, experiment_dir / "input_manifest.json")

    experiment_spec = ExperimentSpec(
        experiment_id=experiment_id,
        dataset_id=dataset_id,
        input_source=input_source,
        prompt_spec_path=str(Path(prompt_spec_path).resolve()),
        model=model,
        trials=trials,
        output_uri_prefix=output_uri_prefix,
        created_at=utc_now_iso(),
        prompt_instances=prompt_instances,
        temperature=temperature,
        base_seed=base_seed,
        top_p=top_p,
        backend=backend,
        code_version=code_version(),
        unset_generation_settings=unset_generation_settings(backend, top_p),
    )
    save_json(experiment_spec.to_dict(), experiment_dir / "experiment_spec.json")
    save_prompt_instances(prompt_instances, experiment_dir / "prompt_instances.json")

    requests = build_requests(
        experiment_id=experiment_id,
        dataset_id=dataset_id,
        model=model,
        input_records=input_records,
        prompt_instances=prompt_instances,
        trials=trials,
        temperature=temperature,
        base_seed=base_seed,
        top_p=top_p,
    )
    local_requests_path = experiment_dir / "requests.jsonl"
    save_requests_jsonl(requests, local_requests_path)
    save_request_metadata_csv(requests, experiment_dir / "request_metadata.csv")

    if backend == "vertex":
        remote_requests_uri = join_gcs_path(output_uri_prefix, experiment_id, "requests.jsonl")
        job_output_prefix = join_gcs_path(output_uri_prefix, experiment_id, "batch_output")
    else:
        # Local backends read and write next to the experiment's artifacts.
        remote_requests_uri = str(local_requests_path.resolve())
        job_output_prefix = str(results_dir.resolve())
    client.upload_file(local_requests_path, remote_requests_uri)

    job = client.submit_batch_job(
        display_name=experiment_id,
        model=model,
        input_jsonl_uri=remote_requests_uri,
        output_uri_prefix=job_output_prefix,
    )

    append_registry_record(
        registry_path,
        BatchJobRecord(
            experiment_id=experiment_id,
            job_id=job.job_id,
            submitted_at=job.submitted_at,
            status=job.status,
            input_jsonl_uri=job.input_jsonl_uri,
            output_uri_prefix=job.output_uri_prefix,
            result_collected="false",
            dataset_id=dataset_id,
            model=model,
            prompt_id=prompt_spec.prompt_id,
            trials=trials,
            temperature=str(temperature),
            base_seed="" if base_seed is None else str(base_seed),
            backend=backend,
        ),
    )

    return experiment_id


def unset_generation_settings(backend: str, top_p: float | None) -> str:
    """Which generation settings were left to the model's defaults (recorded in experiment_spec.json)."""
    if backend == "vertex":
        return (
            ("top_p, " if top_p is None else "")
            + "top_k, max_output_tokens: Vertex/Gemini defaults (not sent); see modelVersion in raw output"
        )
    if backend == "qwen":
        from qwen_api import NOT_SENT

        return ("top_p, " if top_p is None else "") + NOT_SENT
    if backend == "gpt":
        from gpt_api import NOT_SENT

        return ("top_p, " if top_p is None else "") + NOT_SENT
    return "see results/run_info.json (effective_generation_config)"


def build_experiment_id(dataset_id: str, prompt_id: str) -> str:
    timestamp = int(time.time())
    return f"{dataset_id}__{prompt_id}__{timestamp}"


def join_gcs_path(*parts: str) -> str:
    clean_parts = [part.strip("/") for part in parts]
    head = clean_parts[0]
    tail = "/".join(clean_parts[1:])
    return f"{head}/{tail}" if tail else head


def save_json(payload: dict, path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
