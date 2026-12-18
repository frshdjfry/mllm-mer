"""Runner for the music-flamingo backend: run requests on a local GPU.

Reads a requests.jsonl written by `submit-experiment --backend
music-flamingo` (the same request format as the Gemini batch backend),
runs NVIDIA Music Flamingo with Hugging Face transformers on whatever GPU
this process can see, and writes raw_output.jsonl in the same shape as a
Gemini batch output, so `collect-results` parses both the same way.

    python -m music_flamingo run --requests REQ.jsonl --output OUT.jsonl --config CFG.yaml

The launcher (local_backend.py) normally starts this, directly or via Slurm.

Runs made by `run-experiment` use run_folder instead: it reads the requests and the
model from the run folder, and leaves every setting at the model's own default.

    python -m music_flamingo run-folder --run outputs/experiments/<experiment>/runs/<run>
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from provenance import code_version
from schemas import utc_now_iso

# (conversation, temperature, seed, top_p) -> generated text; temperature None = the model's own settings
GenerateFn = Callable[[list[dict[str, Any]], "float | None", "int | None", "float | None"], str]

FAILURE_FILENAME = "run_failed.txt"
RUN_INFO_FILENAME = "run_info.json"
# Music Flamingo's audio placeholder token: in prompt text it duplicates the audio slot.
AUDIO_PLACEHOLDER = "<sound>"
ENVIRONMENT_FILENAME = "environment.txt"
# Which machine and software answered. Separate from run_info.json, which the command that
# submitted the job may still be writing when the job starts.
MACHINE_INFO_FILENAME = "machine_info.json"


def load_config(path: str | Path) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Backend config must be a mapping: {path}")
    model = data.get("model") or {}
    if not model.get("id") or not model.get("revision"):
        raise ValueError("Backend config needs model.id and a pinned model.revision.")
    return data


def model_label(config: dict[str, Any]) -> str:
    """Model name recorded in results: id plus the pinned revision."""
    return f"{config['model']['id']}@{config['model']['revision']}"


def read_requests(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def request_to_conversation(
    request: dict[str, Any],
) -> tuple[list[dict[str, Any]], float | None, int | None, float | None]:
    """Turn one batch request line into a Music Flamingo chat conversation."""
    body = request["request"]
    content: list[dict[str, Any]] = []
    # Keep the order of the request's parts, so both backends get the same prompt.
    for message in body["contents"]:
        for part in message["parts"]:
            if "file_data" in part:
                content.append({"type": "audio", "path": part["file_data"]["file_uri"]})
            elif "text" in part:
                if AUDIO_PLACEHOLDER in part["text"]:
                    raise ValueError(
                        f"Prompt text contains {AUDIO_PLACEHOLDER!r}, Music Flamingo's audio placeholder token; "
                        "it would add a second, empty audio slot. Remove it from the prompt."
                    )
                content.append({"type": "text", "text": part["text"]})
    generation = body.get("generationConfig", {})
    conversation = [{"role": "user", "content": content}]
    # No temperature in the request: None, so the model's own published settings apply (see generate()).
    temperature = generation.get("temperature")
    return conversation, None if temperature is None else float(temperature), generation.get("seed"), generation.get("topP")


def output_line(custom_id: str, text: str) -> dict[str, Any]:
    """Same shape as a Gemini batch output line, so the existing parser applies."""
    return {"custom_id": custom_id, "response": {"candidates": [{"content": {"parts": [{"text": text}]}}]}}


def run(
    requests_path: Path,
    output_path: Path,
    config: dict[str, Any],
    generate: GenerateFn | None = None,
) -> int:
    """Run every request; write output atomically. Returns the number of requests."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failure_path = output_path.parent / FAILURE_FILENAME
    failure_path.unlink(missing_ok=True)
    info: dict[str, Any] = {
        "model": model_label(config),
        "started_at": utc_now_iso(),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "code_version": code_version(),
    }
    write_environment(output_path.parent / ENVIRONMENT_FILENAME)
    try:
        requests = read_requests(requests_path)
        if generate is None:
            generate, environment = build_hf_generator(config)
            info.update(environment)
        tmp_path = output_path.with_suffix(output_path.suffix + ".partial")
        with tmp_path.open("w", encoding="utf-8") as handle:
            for request in requests:
                conversation, temperature, seed, top_p = request_to_conversation(request)
                text = generate(conversation, temperature, seed, top_p)
                handle.write(json.dumps(output_line(request["custom_id"], text)) + "\n")
                handle.flush()
        os.replace(tmp_path, output_path)
        info.update({"finished_at": utc_now_iso(), "requests": len(requests)})
        return len(requests)
    except BaseException:
        failure_path.write_text(traceback.format_exc(), encoding="utf-8")
        info["failed_at"] = utc_now_iso()
        raise
    finally:
        (output_path.parent / RUN_INFO_FILENAME).write_text(json.dumps(info, indent=2), encoding="utf-8")


def write_environment(path: Path) -> None:
    """Full package list of the Python running the model (a lockfile for this run)."""
    result = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    path.write_text(result.stdout if result.returncode == 0 else f"pip freeze failed: {result.stderr}", encoding="utf-8")


def build_hf_generator(config: dict[str, Any]) -> tuple[GenerateFn, dict[str, Any]]:
    """Load the pinned model once and return a generate function plus environment info."""
    import torch
    import transformers
    from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

    model_cfg = config["model"]
    generation_cfg = config.get("generation") or {}
    dtype = getattr(torch, generation_cfg.get("dtype", "bfloat16"))
    processor = AutoProcessor.from_pretrained(model_cfg["id"], revision=model_cfg["revision"])
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        model_cfg["id"], revision=model_cfg["revision"], device_map="auto", torch_dtype=dtype
    )
    max_new_tokens = int(generation_cfg.get("max_new_tokens", 1024))
    effective: dict[str, Any] = {}

    def generate(conversation: list[dict[str, Any]], temperature: float | None, seed: int | None, top_p: float | None) -> str:
        inputs = processor.apply_chat_template(
            [conversation], tokenize=True, add_generation_prompt=True, return_dict=True
        ).to(model.device, dtype=model.dtype)  # audio features must match the weights' dtype; token ids are not cast
        kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature is None:
            # Nothing chosen by us: generate() uses the model's own generation_config.json
            # (decision 2026-11-24, docs/decisions.md). What that means is recorded below.
            if top_p is not None:
                raise ValueError("top_p was given without a temperature; give both or neither.")
        elif temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature)
            if top_p is not None:
                kwargs["top_p"] = top_p
        else:
            kwargs.update(do_sample=False)
        if seed is not None:
            torch.manual_seed(seed)
        key = ("model_default" if temperature is None else f"temperature={temperature}") + (
            "" if top_p is None else f",top_p={top_p}"
        )
        if key not in effective:
            # Everything generate() will use, including library defaults we did not set.
            config = copy.deepcopy(model.generation_config)
            config.update(**kwargs)
            effective[key] = config.to_dict()
        outputs = model.generate(**inputs, **kwargs)
        return processor.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    environment = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda or "",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "dtype": str(dtype),
        "max_new_tokens": max_new_tokens,
        "effective_generation_config": effective,  # filled during the run
    }
    return generate, environment


# --- runs made by run-experiment ---------------------------------------------------


def run_folder(folder: Path, answer: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None) -> int:
    """Answer every request in a run folder. Returns the number of requests.

    answer takes a conversation and returns text, finish_reason and output_tokens; the
    default loads the model. Answers are added to raw_output.jsonl.partial as they come,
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
        if answer is None:
            answer, environment = load_model(model["model_name"], model["revision"])
            info.update(environment)
        with partial_path.open("w", encoding="utf-8") as handle:
            for number, request in enumerate(requests, start=1):
                print(f"Request {number} of {len(requests)}: {request['custom_id']}", flush=True)
                if request["temperature"] is not None:
                    raise ValueError("A temperature was given, but run-experiment leaves every setting to the model.")
                result = answer(request["conversation"])
                line = {"custom_id": request["custom_id"], "response": {
                    "candidates": [{"content": {"parts": [{"text": result["text"]}]}, "finishReason": result["finish_reason"]}],
                    "modelVersion": f"{model['model_name']}@{model['revision']}",
                    "usageMetadata": {"output_tokens": result["output_tokens"]},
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
    end_tokens = settings.eos_token_id if isinstance(settings.eos_token_id, list) else [settings.eos_token_id]

    def answer(conversation: list[dict[str, Any]]) -> dict[str, Any]:
        inputs = processor.apply_chat_template(
            [conversation], tokenize=True, add_generation_prompt=True, return_dict=True
        ).to(model.device, dtype=model.dtype)  # audio features must match the weights' dtype; token ids are not cast
        tokens = model.generate(**inputs)[:, inputs.input_ids.shape[1]:]
        return {
            "text": processor.batch_decode(tokens, skip_special_tokens=True)[0],
            "output_tokens": int(tokens.shape[1]),
            # An answer that does not end with an end token was cut off at the length limit.
            "finish_reason": "STOP" if int(tokens[0, -1]) in end_tokens else "MAX_TOKENS",
        }

    return answer, {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda or "",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "dtype": str(model.dtype),
        "generation_config": settings.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Music Flamingo requests on a local GPU.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Run a requests.jsonl and write raw_output.jsonl.")
    run_parser.add_argument("--requests", required=True, type=Path)
    run_parser.add_argument("--output", required=True, type=Path)
    run_parser.add_argument("--config", required=True, type=Path)
    folder_parser = sub.add_parser("run-folder", help="Answer the requests in a run folder made by run-experiment.")
    folder_parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "run-folder":
        print(f"Answered {run_folder(args.run)} requests in {args.run}")
        return
    count = run(args.requests, args.output, load_config(args.config))
    print(f"Wrote {count} responses to {args.output}")


if __name__ == "__main__":
    main()
