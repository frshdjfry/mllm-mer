"""Runs NVIDIA's Flamingo models on this computer's GPU, with Hugging Face transformers.

Music Flamingo and Audio Flamingo Next: NVIDIA publishes both for the same transformers class.

    python -m music_flamingo run-folder --run outputs/experiments/<experiment>/runs/<run>

It reads the requests and the model from the run folder, and writes the answers there in
the same shape as a Gemini batch output. Every setting stays at the model's own default.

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
    from the real model also peak_gpu_memory_gb; the default loads the model. Answers are added to raw_output.jsonl.partial as they come,
    and the file gets its final name once every request is answered.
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
            answer, environment = load_model(model["model_name"], model["revision"])
            info.update(environment)
        info["model_loaded_at"] = utc_now_iso()  # from here until finished_at, the time went into answering
        with partial_path.open("w", encoding="utf-8") as handle:
            for number, request in enumerate(requests, start=1):
                print(f"Request {number} of {len(requests)}: {request['custom_id']}", flush=True)
                check_audio(request, checksums[request["custom_id"]])
                result = answer(request["conversation"])
                if "peak_gpu_memory_gb" in result:
                    info["peak_gpu_memory_gb"] = result["peak_gpu_memory_gb"]  # the highest so far in this run
                line = {"custom_id": request["custom_id"], "response": {
                    "candidates": [{"content": {"parts": [{"text": result["text"]}]}, "finishReason": result["finish_reason"]}],
                    "modelVersion": f"{model['model_name']}@{model['revision']}",
                    "usageMetadata": {"input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"]},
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


def load_model(name: str, revision: str) -> tuple[Callable[[list[dict[str, Any]]], dict[str, Any]], dict[str, Any]]:
    """Load the pinned model once. Returns the function that answers, and a record of the software used.

    generate() is given the inputs only, so every setting, the answer length included, is
    the one in the model's own generation_config.json.
    """
    import torch
    import transformers
    from transformers import AutoProcessor, MusicFlamingoForConditionalGeneration

    processor = AutoProcessor.from_pretrained(name, revision=revision)
    # dtype="auto": the number format the weights were published in.
    model = MusicFlamingoForConditionalGeneration.from_pretrained(name, revision=revision, device_map="auto", dtype="auto")
    settings = model.generation_config
    gpu_count = torch.cuda.device_count()
    end_tokens = settings.eos_token_id if isinstance(settings.eos_token_id, list) else [settings.eos_token_id]

    def answer(conversation: list[dict[str, Any]]) -> dict[str, Any]:
        inputs = processor.apply_chat_template(
            [conversation], tokenize=True, add_generation_prompt=True, return_dict=True
        ).to(model.device, dtype=model.dtype)  # audio features must match the weights' dtype; token ids are not cast
        tokens = model.generate(**inputs)[:, inputs.input_ids.shape[1]:]
        return {
            "text": processor.batch_decode(tokens, skip_special_tokens=True)[0],
            "input_tokens": int(inputs.input_ids.shape[1]),
            "output_tokens": int(tokens.shape[1]),
            # An answer that does not end with an end token was cut off at the length limit.
            "finish_reason": "STOP" if int(tokens[0, -1]) in end_tokens else "MAX_TOKENS",
            "peak_gpu_memory_gb": round(sum(torch.cuda.max_memory_reserved(gpu) for gpu in range(gpu_count)) / 1e9, 1),
        }

    return answer, {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda or "",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "gpu_count": gpu_count,
        "dtype": str(model.dtype),
        "generation_config": settings.to_dict(),
        "settings_used": settings_used(settings),
    }


def settings_used(settings: Any) -> dict[str, Any]:
    """The settings that decide how the model answers. Where its own file leaves one empty, transformers fills it in.

    With do_sample false the model always takes the most likely next token, and temperature, top_p and top_k do nothing.
    """
    own = {name: value for name, value in settings.to_dict().items() if value is not None}
    # The same function that generate() uses. Its name starts with _, so check it when the pinned transformers changes.
    used = {**settings._get_default_generation_params(), **own}
    return {name: used[name] for name in (
        "do_sample", "temperature", "top_p", "top_k", "num_beams", "repetition_penalty", "max_new_tokens")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Flamingo model on this computer's GPU.")
    sub = parser.add_subparsers(dest="command", required=True)
    folder_parser = sub.add_parser("run-folder", help="Answer the requests in a run folder made by run-experiment.")
    folder_parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    print(f"Answered {run_folder(args.run)} requests in {args.run}")


if __name__ == "__main__":
    main()
