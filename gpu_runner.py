"""Answers the requests of one run with a model on this computer's GPU.

    python -m gpu_runner run-folder --run outputs/experiments/<experiment>/runs/<run>

It reads the requests and the model from the run folder, and writes the answers there in
the same shape as a Gemini batch output. What differs between models, loading one and asking
it, is in a file for each family: flamingo.py, qwen_omni.py and moss_music.py.

The launcher (local_backend.py) normally starts this, directly or as a Slurm job.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from model_config import current_backend
from provenance import code_version, sha256_file
from schemas import utc_now_iso

FAILURE_FILENAME = "run_failed.txt"
RUN_INFO_FILENAME = "run_info.json"
ENVIRONMENT_FILENAME = "environment.txt"
# Which machine and software answered. Separate from run_info.json, which the command that
# submitted the job may still be writing when the job starts.
MACHINE_INFO_FILENAME = "machine_info.json"


def read_requests(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_environment(path: Path) -> None:
    """Full package list of the Python running the model (a lockfile for this run)."""
    result = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    path.write_text(result.stdout if result.returncode == 0 else f"pip freeze failed: {result.stderr}", encoding="utf-8")


def run_folder(folder: Path, answer: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None) -> int:
    """Answer every request in a run folder. Returns the number of requests.

    answer takes a conversation and returns text, finish_reason, input_tokens and output_tokens, and
    from the real model also peak_gpu_memory_gb; the default loads the model. A model that can write its reasoning
    first also returns reasoning and reasoning_tokens, which output_tokens includes.
    Answers are added to raw_output.jsonl.partial as they come, and the file gets its final name once every
    request is answered.
    """
    info: dict[str, Any] = {
        "started_at": utc_now_iso(),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "code_version": code_version(),
    }
    (folder / FAILURE_FILENAME).unlink(missing_ok=True)
    write_environment(folder / ENVIRONMENT_FILENAME)
    partial_path = folder / "raw_output.jsonl.partial"
    try:
        model = json.loads((folder / RUN_INFO_FILENAME).read_text(encoding="utf-8"))["model"]
        requests = read_requests(folder / "native_requests.jsonl")
        shared = read_requests(folder.resolve().parent.parent / "requests.jsonl")  # the experiment's; has the checksums
        checksums = {line["request_id"]: line["audio"]["sha256"] for line in shared if line["audio"]}
        if answer is None:
            answer, environment = load_model(model)
            info.update(environment)
        info["model_loaded_at"] = utc_now_iso()  # from here until finished_at, the time went into answering
        with partial_path.open("w", encoding="utf-8") as handle:
            for number, request in enumerate(requests, start=1):
                print(f"Request {number} of {len(requests)}: {request['custom_id']}", flush=True)
                check_audio(request, checksums[request["custom_id"]])
                result = answer(request["conversation"])
                if "peak_gpu_memory_gb" in result:
                    info["peak_gpu_memory_gb"] = result["peak_gpu_memory_gb"]  # the highest so far in this run
                parts = [{"text": result["text"]}]
                usage = {"input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"]}
                if "reasoning_tokens" in result:  # in Gemini's layout for the text and GPT's for the count, which answers.py reads
                    if result["reasoning"]:
                        parts.insert(0, {"text": result["reasoning"], "thought": True})
                    usage["output_tokens_details"] = {"reasoning_tokens": result["reasoning_tokens"]}
                line = {"custom_id": request["custom_id"], "response": {
                    "candidates": [{"content": {"parts": parts}, "finishReason": result["finish_reason"]}],
                    "modelVersion": f"{model['model_name']}@{model['revision']}",
                    "usageMetadata": usage,
                }}
                handle.write(json.dumps(line) + "\n")
                handle.flush()
        os.replace(partial_path, folder / "raw_output.jsonl")
        info["finished_at"] = utc_now_iso()
        return len(requests)
    except BaseException:
        (folder / FAILURE_FILENAME).write_text(traceback.format_exc(), encoding="utf-8")
        info["failed_at"] = utc_now_iso()
        raise
    finally:
        (folder / MACHINE_INFO_FILENAME).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def check_audio(request: dict[str, Any], sha256: str) -> None:
    """Stop if a file is not the one run-experiment checked: it may have been replaced while the job waited its turn."""
    for part in request["conversation"][0]["content"]:
        if part["type"] == "audio" and sha256_file(Path(part["path"])) != sha256:
            raise ValueError(f"{part['path']} was changed after the run was sent.")


def load_model(model: dict[str, Any]) -> tuple[Callable[[list[dict[str, Any]]], dict[str, Any]], dict[str, Any]]:
    """Load the pinned model once, with the code for its family.

    Returns the function that answers, and a record of the software used.
    """
    backend = current_backend(model["backend"])
    if backend == "flamingo":
        import flamingo

        return flamingo.load_model(model["model_name"], model["revision"])
    if backend == "qwen-open":
        import qwen_omni

        return qwen_omni.load_model(model["model_name"], model["revision"], model["settings_sent"])
    if backend == "moss":
        import moss_music

        return moss_music.load_model(model["model_name"], model["revision"], model["settings_sent"])
    raise ValueError(f"There is no code to run a model of the backend {model['backend']!r} on a GPU.")


def split_reasoning(tokens: list[int], think_start: int, think_end: int) -> tuple[list[int], list[int]]:
    """The tokens of the reasoning, with its <think> marks, and those of the answer.

    The answer starts after the last </think>, as in the model's own chat template.
    Reasoning that never ended is not an answer.
    """
    if think_end in tokens:
        end = len(tokens) - tokens[::-1].index(think_end)
        return tokens[:end], tokens[end:]
    if think_start in tokens:
        return tokens, []
    return [], tokens


def describe_software(model: Any, settings: Any, passed: dict[str, Any] | None = None) -> dict[str, Any]:
    """The part of machine_info.json about the GPU, the software and the settings.

    settings are those that generate() starts from, and passed is what it is given on top of them.
    """
    import torch
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda or "",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "gpu_count": torch.cuda.device_count(),
        "dtype": str(model.dtype),
        "generation_config": model.generation_config.to_dict(),
        "settings_used": settings_used(settings, passed),
    }


def peak_gpu_memory_gb() -> float:
    """The most GPU memory reserved so far, over all GPUs."""
    import torch

    return round(sum(torch.cuda.max_memory_reserved(gpu) for gpu in range(torch.cuda.device_count())) / 1e9, 1)


def settings_used(settings: Any, passed: dict[str, Any] | None = None) -> dict[str, Any]:
    """The settings that decide how the model answers. Where its own file leaves one empty, transformers fills it in.

    With do_sample false the model always takes the most likely next token, and temperature, top_p and top_k do nothing.
    """
    own = {name: value for name, value in settings.to_dict().items() if value is not None}
    # The same function that generate() uses. Its name starts with _, so check it when a pinned transformers changes.
    # transformers 4 (MOSS-Music's) has no such function: there a new, empty settings object holds the values filled in.
    if hasattr(settings, "_get_default_generation_params"):
        defaults = settings._get_default_generation_params()
    else:
        defaults = {name: value for name, value in type(settings)().to_dict().items() if value is not None}
    used = {**defaults, **own, **(passed or {})}
    return {name: used[name] for name in (
        "do_sample", "temperature", "top_p", "top_k", "num_beams", "repetition_penalty", "max_new_tokens")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a model on this computer's GPU.")
    sub = parser.add_subparsers(dest="command", required=True)
    folder_parser = sub.add_parser("run-folder", help="Answer the requests in a run folder made by run-experiment.")
    folder_parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    print(f"Answered {run_folder(args.run)} requests in {args.run}")


if __name__ == "__main__":
    main()
