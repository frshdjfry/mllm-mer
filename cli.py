from __future__ import annotations

import argparse
import os
from pathlib import Path

import qwen_api
from collect import run_collect_results, run_rebuild_results
from experiment import build_experiment, describe_experiment
from local_backend import RunFolderClient, load_machine_config
from model_config import load_model
from run_experiment import (
    RunStopped,
    describe_result,
    describe_resume,
    describe_run,
    prepare_resume,
    prepare_run,
    resume_run,
    send_run,
)
from submit import (
    BACKENDS,
    run_submit_experiment,
    run_submit_local_experiment,
    run_submit_qwen_experiment,
    run_submit_text_experiment,
)
from vertex_batch import VertexBatchClient

DEFAULT_REGISTRY_PATH = Path("outputs/registry/experiments_registry.csv")
DEFAULT_ARTIFACTS_ROOT = Path("outputs/experiments")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run audio LLM experiments (Gemini on Vertex AI, Music Flamingo on a local/Slurm GPU, or Qwen Omni on Model Studio).")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_requests_parser = subparsers.add_parser(
        "build-requests",
        help="Build an experiment: the requests for a list of songs and a prompt. Sends nothing.",
    )
    build_requests_parser.add_argument("--dataset", required=True, help="Short dataset name, e.g. emma")
    build_requests_parser.add_argument("--prompt-spec", required=True, help="Path to YAML prompt spec file")
    build_requests_parser.add_argument("--audio-list", help="CSV with item_id, audio_path, sha256 and optional trials")
    build_requests_parser.add_argument("--audio-folder", help="Local folder that the audio list's paths start from")
    build_requests_parser.add_argument(
        "--transcriptions", help="For text-only experiments, instead of an audio list: CSV with file_id and transcription",
    )
    build_requests_parser.add_argument(
        "--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT),
        help=f"Where experiment folders are made (default: {DEFAULT_ARTIFACTS_ROOT})",
    )

    run_parser = subparsers.add_parser(
        "run-experiment",
        help="Check an experiment and show what one model would receive. Sends it only with --send.",
    )
    run_parser.add_argument("--experiment", required=True, help="Experiment name printed by build-requests")
    run_parser.add_argument("--model", required=True, help="Model name from config/models.yaml, e.g. gemini-4-neon")
    run_parser.add_argument("--audio-folder", default="", help="Where this model reads the audio: gs://bucket/folder for Gemini, a local folder for the others")
    run_parser.add_argument(
        "--batch-folder", default="",
        help="[Gemini] gs:// folder for the request file and answers. Needed only without audio "
        "(default: gemini-batch-runs in the audio's bucket)",
    )
    run_parser.add_argument(
        "--machine-config", help="[Music Flamingo] YAML saying how to start a job on this computer "
        "(copy config/cambridge-hpc.example.yaml)",
    )
    run_parser.add_argument("--send", action="store_true", help="Really send the requests. Without it, nothing is sent")
    add_shared_args(run_parser)

    resume_parser = subparsers.add_parser(
        "resume-run",
        help="Continue a Qwen run that stopped, keeping the answers it already has. Sends only with --send.",
    )
    resume_parser.add_argument("--experiment", required=True, help="Experiment name")
    resume_parser.add_argument("--run", required=True, help="Run name, e.g. qwen3.8-omni-flash__20261218T1500")
    resume_parser.add_argument("--send", action="store_true", help="Really send the rest. Without it, nothing is sent")
    add_shared_args(resume_parser)

    submit_parser = subparsers.add_parser("submit-experiment", help="Create and submit a batch experiment.")
    submit_parser.add_argument(
        "--backend", choices=BACKENDS, default="vertex",
        help="vertex = Gemini batch on Vertex AI (default); music-flamingo = local GPU or Slurm; "
        "qwen = Qwen Omni via Alibaba Cloud Model Studio (key in .env)",
    )
    submit_parser.add_argument("--dataset-uri", help="[vertex] GCS dataset URI such as gs://bucket/prefix")
    submit_parser.add_argument("--dataset-dir", help="[music-flamingo, qwen] local folder of audio files")
    submit_parser.add_argument("--prompt-spec", required=True, help="Path to YAML prompt spec file")
    submit_parser.add_argument("--model", help="[vertex] Vertex model resource name; [qwen] e.g. qwen3.5-omni-plus-2026-03-15 (dated snapshot)")
    submit_parser.add_argument("--trials", required=True, type=int, help="Number of trials per file/prompt")
    submit_parser.add_argument("--output-uri-prefix", help="[vertex] GCS prefix for batch inputs/outputs")
    submit_parser.add_argument("--backend-config", help="[music-flamingo] backend config YAML (model, Slurm)")
    submit_parser.add_argument(
        "--launcher", choices=("local", "slurm"), default="slurm",
        help="[music-flamingo] run on this machine's GPU, or submit a Slurm job (default)",
    )
    add_generation_args(submit_parser)
    add_shared_args(submit_parser)

    submit_text_parser = subparsers.add_parser(
        "submit-text-experiment",
        help="Create and submit a text-only batch experiment from a CSV.",
    )
    submit_text_parser.add_argument("--input-csv", required=True, help="CSV path with file_id and transcription")
    submit_text_parser.add_argument("--prompt-spec", required=True, help="Path to YAML prompt spec file")
    submit_text_parser.add_argument("--model", required=True, help="Vertex model resource name")
    submit_text_parser.add_argument("--trials", required=True, type=int, help="Number of trials per row/prompt")
    submit_text_parser.add_argument("--output-uri-prefix", required=True, help="GCS prefix for batch inputs/outputs")
    add_generation_args(submit_text_parser)
    add_shared_args(submit_text_parser)

    collect_parser = subparsers.add_parser("collect-results", help="Collect completed batch results.")
    add_shared_args(collect_parser)

    rebuild_parser = subparsers.add_parser(
        "rebuild-results",
        help="Rebuild results tables of collected jobs from their saved raw output (raw output is not changed).",
    )
    add_shared_args(rebuild_parser)

    return parser


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature sent with every request (default: 1.0, Gemini 3's default).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base seed; trial i uses seed + i. Omit to let the model choose a random seed.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling: sample only from the most likely tokens whose probabilities add up to "
        "this value. Omit to use the model's default (not sent).",
    )


def add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--registry-path",
        default=str(DEFAULT_REGISTRY_PATH),
        help=f"CSV registry path (default: {DEFAULT_REGISTRY_PATH})",
    )
    parser.add_argument(
        "--artifacts-root",
        default=str(DEFAULT_ARTIFACTS_ROOT),
        help=f"Local experiment artifact root (default: {DEFAULT_ARTIFACTS_ROOT})",
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("GOOGLE_CLOUD_PROJECT"),
        help="Google Cloud project id. Defaults to GOOGLE_CLOUD_PROJECT.",
    )
    parser.add_argument(
        "--location",
        default=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
        help="Vertex AI location. Defaults to GOOGLE_CLOUD_LOCATION or global.",
    )


def run_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        backend = load_model(args.model).backend
        if args.machine_config and backend != "music-flamingo":
            parser.error("--machine-config is only for Music Flamingo; remove it")
        if backend == "music-flamingo":
            if not args.machine_config:
                parser.error("--machine-config is required for Music Flamingo")
            client = RunFolderClient(load_machine_config(args.machine_config))
        elif backend == "vertex":
            if not args.project:
                parser.error("--project is required for Gemini, or set GOOGLE_CLOUD_PROJECT")
            client = VertexBatchClient(project=args.project, location=args.location)
        else:
            client = connect_to_qwen()
        run = prepare_run(
            args.experiment, args.model, args.artifacts_root, client,
            audio_folder=args.audio_folder, batch_folder=args.batch_folder,
        )
        print(describe_run(run))
        if not args.send:
            print("\nNothing was sent. Add --send to send it.")
            return
        if backend == "qwen" or (backend == "music-flamingo" and client.launcher == "local"):
            print(f"\nDone. {describe_result(send_run(run, client, Path(args.registry_path)))}")
            return
        folder = send_run(run, client, Path(args.registry_path), project=args.project, location=args.location)
    except RunStopped as error:
        raise SystemExit(str(error)) from error
    except (ValueError, OSError) as error:
        raise SystemExit(f"Stopped: {error}") from error
    print(f"\nSent. Run folder: {folder}\nGet the answers later with: python cli.py collect-results")


def resume_command_line(args: argparse.Namespace) -> None:
    try:
        call = connect_to_qwen()
        run = prepare_resume(args.experiment, args.run, args.artifacts_root)
        print(describe_resume(run))
        if not args.send:
            print("\nNothing was sent. Add --send to continue the run.")
            return
        print(f"\nDone. {describe_result(resume_run(run, call, Path(args.registry_path)))}")
    except RunStopped as error:
        raise SystemExit(str(error)) from error
    except (ValueError, OSError) as error:
        raise SystemExit(f"Stopped: {error}") from error


def connect_to_qwen():
    """The function that calls Qwen. Makes no call, but stops here if the key or the openai package is missing."""
    try:
        return qwen_api.build_openai_call(*qwen_api.api_settings())
    except ModuleNotFoundError as error:
        raise ValueError(f"The Python package {error.name!r} is missing. Install it with: pip install 'openai>=1.52'") from error


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "build-requests":
        try:
            folder = build_experiment(
                dataset_id=args.dataset,
                prompt_spec_path=args.prompt_spec,
                experiments_root=args.artifacts_root,
                audio_list=args.audio_list,
                audio_folder=args.audio_folder,
                transcriptions=args.transcriptions,
            )
        except (ValueError, OSError) as error:
            raise SystemExit(f"Nothing was built. {error}") from error
        print(describe_experiment(folder))
        return

    if args.command == "run-experiment":
        run_command(parser, args)
        return

    if args.command == "resume-run":
        resume_command_line(args)
        return

    project = args.project
    backend = getattr(args, "backend", "vertex")
    if args.command == "submit-experiment" and backend == "music-flamingo":
        for flag, value in (("--dataset-dir", args.dataset_dir), ("--backend-config", args.backend_config)):
            if not value:
                parser.error(f"{flag} is required with --backend music-flamingo")
        for flag, value in (
            ("--model", args.model),  # the model comes from --backend-config
            ("--dataset-uri", args.dataset_uri),
            ("--output-uri-prefix", args.output_uri_prefix),
        ):
            if value:
                parser.error(f"{flag} is not used with --backend music-flamingo; remove it")
    elif args.command == "submit-experiment" and backend == "qwen":
        for flag, value in (("--dataset-dir", args.dataset_dir), ("--model", args.model)):
            if not value:
                parser.error(f"{flag} is required with --backend qwen")
        for flag, value in (
            ("--dataset-uri", args.dataset_uri),
            ("--output-uri-prefix", args.output_uri_prefix),
            ("--backend-config", args.backend_config),
        ):
            if value:
                parser.error(f"{flag} is not used with --backend qwen; remove it")
    elif args.command in {"submit-experiment", "submit-text-experiment"}:
        if not project:
            parser.error("--project is required, or set GOOGLE_CLOUD_PROJECT")
        if args.command == "submit-experiment":
            for flag, value in (
                ("--dataset-uri", args.dataset_uri),
                ("--model", args.model),
                ("--output-uri-prefix", args.output_uri_prefix),
            ):
                if not value:
                    parser.error(f"{flag} is required with --backend vertex")
            for flag, value in (("--dataset-dir", args.dataset_dir), ("--backend-config", args.backend_config)):
                if value:
                    parser.error(f"{flag} is not used with --backend vertex; remove it")

    if args.command in {"submit-experiment", "submit-text-experiment"}:
        if not 0.0 <= args.temperature <= 2.0:
            parser.error("--temperature must be between 0.0 and 2.0")
        if args.top_p is not None and not 0.0 < args.top_p <= 1.0:
            parser.error("--top-p must be greater than 0.0 and at most 1.0")
        if args.top_p is not None and args.temperature == 0.0:
            parser.error("--top-p cannot be combined with --temperature 0; omit it")
        if args.seed is not None and not (
            -(2**31) <= args.seed and args.seed + args.trials - 1 <= 2**31 - 1
        ):
            parser.error("--seed plus trials must stay within the 32-bit integer range")

    registry_path = Path(args.registry_path)
    artifacts_root = Path(args.artifacts_root)

    if args.command == "submit-experiment" and backend == "music-flamingo":
        experiment_id = run_submit_local_experiment(
            dataset_dir=args.dataset_dir,
            prompt_spec_path=args.prompt_spec,
            trials=args.trials,
            registry_path=registry_path,
            local_artifacts_root=artifacts_root,
            backend_config=args.backend_config,
            launcher=args.launcher,
            temperature=args.temperature,
            base_seed=args.seed,
            top_p=args.top_p,
        )
        print(experiment_id)
        return

    if args.command == "submit-experiment" and backend == "qwen":
        experiment_id = run_submit_qwen_experiment(
            dataset_dir=args.dataset_dir,
            prompt_spec_path=args.prompt_spec,
            model=args.model,
            trials=args.trials,
            registry_path=registry_path,
            local_artifacts_root=artifacts_root,
            temperature=args.temperature,
            base_seed=args.seed,
            top_p=args.top_p,
        )
        print(experiment_id)
        return

    if args.command == "submit-experiment":
        experiment_id = run_submit_experiment(
            dataset_uri=args.dataset_uri,
            prompt_spec_path=args.prompt_spec,
            model=args.model,
            trials=args.trials,
            output_uri_prefix=args.output_uri_prefix,
            registry_path=registry_path,
            local_artifacts_root=artifacts_root,
            project=project,
            location=args.location,
            temperature=args.temperature,
            base_seed=args.seed,
            top_p=args.top_p,
        )
        print(experiment_id)
        return

    if args.command == "submit-text-experiment":
        experiment_id = run_submit_text_experiment(
            input_csv=args.input_csv,
            prompt_spec_path=args.prompt_spec,
            model=args.model,
            trials=args.trials,
            output_uri_prefix=args.output_uri_prefix,
            registry_path=registry_path,
            local_artifacts_root=artifacts_root,
            project=project,
            location=args.location,
            temperature=args.temperature,
            base_seed=args.seed,
            top_p=args.top_p,
        )
        print(experiment_id)
        return

    if args.command == "collect-results":
        collected = run_collect_results(
            registry_path=registry_path,
            local_artifacts_root=artifacts_root,
            project=project,
            location=args.location,
        )
        if collected:
            for experiment_id in collected:
                print(experiment_id)
        else:
            print("No completed jobs were collected.")
        return

    if args.command == "rebuild-results":
        rebuilt = run_rebuild_results(registry_path=registry_path, local_artifacts_root=artifacts_root)
        for experiment_id in rebuilt:
            print(experiment_id)
        print(f"Rebuilt {len(rebuilt)} results tables.")
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
