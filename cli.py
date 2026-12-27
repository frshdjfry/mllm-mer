from __future__ import annotations

import argparse
import os
from pathlib import Path

import qwen_api
from collect import run_collect_results, run_rebuild_results
from experiment import build_experiment, describe_experiment
from experiment_files import DEFAULT_ARTIFACTS_ROOT
from local_backend import LocalGpuClient, load_machine_config
from model_config import load_model, on_own_gpu
from openai_batch import OpenAIBatchClient
from results_table import summarise_run
from run_experiment import (
    DEFAULT_REGISTRY_PATH,
    PreparedRun,
    RunStopped,
    describe_resume,
    describe_run,
    load_run,
    prepare_resume,
    prepare_retry,
    prepare_run,
    resume_run,
    send_run,
)
from vertex_batch import VertexBatchClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run listening experiments with audio language models (Gemini, GPT, Qwen, Flamingo).")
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
        "--machine-config", help="[Models on our own GPU: Flamingo, Qwen3-Omni] YAML saying how to start a job on this computer "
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

    retry_parser = subparsers.add_parser(
        "retry-run",
        help="Send the requests of a finished run that are not ok once more, unchanged. Sends only with --send.",
    )
    retry_parser.add_argument("--experiment", required=True, help="Experiment name")
    retry_parser.add_argument("--run", required=True, help="Run name, e.g. qwen3.8-omni-flash__20261218T1500")
    retry_parser.add_argument(
        "--not-received", nargs="+", metavar="RUN", default=[],
        help="[Gemini, GPT] Earlier retries that Google or OpenAI may have received, but that you looked for and did not find among its "
        "batch jobs. retry-run says when you need this, and names them",
    )
    retry_parser.add_argument("--send", action="store_true", help="Really send them. Without it, nothing is sent")
    add_shared_args(retry_parser)

    collect_parser = subparsers.add_parser("collect-results", help="Collect completed batch results.")
    add_shared_args(collect_parser)

    rebuild_parser = subparsers.add_parser(
        "rebuild-results",
        help="Make the results tables again from the saved raw answers, which are only read.",
    )
    which = rebuild_parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--experiment", help="Only this experiment")
    which.add_argument("--all", action="store_true", help="Every experiment. Also writes the tables from before 2026-12-18 again, "
                       "with the columns described in the README")
    add_shared_args(rebuild_parser)

    return parser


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
        if args.machine_config and not on_own_gpu(backend):
            parser.error("--machine-config is only for models on our own GPU; remove it")
        if on_own_gpu(backend):
            if not args.machine_config:
                parser.error("--machine-config is required for models on our own GPU")
            client = LocalGpuClient(load_machine_config(args.machine_config))
        elif backend == "vertex":
            if not args.project:
                parser.error("--project is required for Gemini, or set GOOGLE_CLOUD_PROJECT")
            client = VertexBatchClient(project=args.project, location=args.location)
        elif backend == "openai":
            client = connect_to(OpenAIBatchClient)
        else:
            client = connect_to_qwen()
        run = prepare_run(
            args.experiment, args.model, args.artifacts_root, client,
            audio_folder=args.audio_folder, batch_folder=args.batch_folder,
        )
        show_and_send(run, client, args, project=args.project, location=args.location)
    except RunStopped as error:
        raise SystemExit(str(error)) from error
    except (ValueError, OSError) as error:
        raise SystemExit(f"Stopped: {error}") from error


def show_and_send(run: PreparedRun, client, args: argparse.Namespace, project: str, location: str) -> None:
    """Show what would be sent. Send it only with --send."""
    print(describe_run(run))
    if not args.send:
        print("\nNothing was sent. Add --send to send it.")
        return
    folder = send_run(run, client, Path(args.registry_path), project=project, location=location)
    if run.model.backend == "qwen-closed" or (on_own_gpu(run.model.backend) and client.launcher == "local"):
        print(f"\nDone. {summarise_run(folder)}")
    else:
        print(f"\nSent. Run folder: {folder}\nGet the answers later with: python cli.py collect-results")


def retry_command_line(args: argparse.Namespace) -> None:
    try:
        _, info, _, _ = load_run(args.experiment, args.run, args.artifacts_root)
        project, location = info.get("project", ""), info.get("location", "")
        backend = info["model"]["backend"]
        if backend == "vertex":
            client = VertexBatchClient(project=project, location=location)
        elif backend == "openai":
            client = connect_to(OpenAIBatchClient)
        elif backend == "qwen-closed":
            client = connect_to_qwen()
        else:
            client = LocalGpuClient(info["machine_config"])
        run = prepare_retry(args.experiment, args.run, args.artifacts_root, client, not_received=args.not_received)
        show_and_send(run, client, args, project, location)
    except RunStopped as error:
        raise SystemExit(str(error)) from error
    except (ValueError, OSError) as error:
        raise SystemExit(f"Stopped: {error}") from error


def resume_command_line(args: argparse.Namespace) -> None:
    try:
        call = connect_to_qwen()
        run = prepare_resume(args.experiment, args.run, args.artifacts_root)
        print(describe_resume(run))
        if not args.send:
            print("\nNothing was sent. Add --send to continue the run.")
            return
        print(f"\nDone. {summarise_run(resume_run(run, call, Path(args.registry_path)))}")
    except RunStopped as error:
        raise SystemExit(str(error)) from error
    except (ValueError, OSError) as error:
        raise SystemExit(f"Stopped: {error}") from error


def connect_to_qwen():
    """The function that calls Qwen."""
    return connect_to(lambda: qwen_api.build_openai_call(*qwen_api.api_settings()))


def connect_to(make_client):
    """Qwen's or OpenAI's client. Makes no call, but stops here if the key or the openai package is missing."""
    try:
        return make_client()
    except ModuleNotFoundError as error:
        raise ValueError(f"The Python package {error.name!r} is missing. Install it with: pip install 'openai>=3.74.1'") from error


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

    if args.command == "retry-run":
        retry_command_line(args)
        return

    registry_path = Path(args.registry_path)
    artifacts_root = Path(args.artifacts_root)

    if args.command == "collect-results":
        collected = run_collect_results(
            registry_path=registry_path,
            local_artifacts_root=artifacts_root,
            project=args.project,
            location=args.location,
        )
        if collected:
            for experiment_id in collected:
                print(experiment_id)
        else:
            print("No completed jobs were collected.")
        return

    if args.command == "rebuild-results":
        try:
            rebuilt = run_rebuild_results(registry_path, artifacts_root, only=args.experiment)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        for experiment_id in rebuilt:
            print(experiment_id)
        print(f"Rebuilt {len(rebuilt)} results tables.")
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
