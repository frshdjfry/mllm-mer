"""Loads the OpenMOSS team's MOSS-Music models with Hugging Face transformers, and asks them.

MOSS-Music-8B-Instruct answers directly. MOSS-Music-8B-Thinking writes its reasoning first.
gpu_runner.py starts this, and does everything that is the same for every model on a GPU of ours.

The code that runs these models is the makers' own, from GitHub. It has no licence file, so it is never
copied into this repository: clone it on the computer with the GPU, at CODE_COMMIT, and set MOSS_MUSIC_CODE
to that folder (in the machine config's setup lines). The steps are those of its infer.py, without sampling
(docs/decisions.md, 2026-12-28).
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gpu_runner import describe_software, peak_gpu_memory_gb, split_reasoning

# https://github.com/OpenMOSS/MOSS-Music. The model files beside the weights on Hugging Face are older: do not use them.
CODE_COMMIT = "fb6f00169c3b6d469c8c22720df949e047aad1e5"
CODE_VARIABLE = "MOSS_MUSIC_CODE"


def load_model(
    name: str, revision: str, settings_sent: dict[str, Any],
) -> tuple[Callable[[list[dict[str, Any]]], dict[str, Any]], dict[str, Any]]:
    """Load the pinned model once. Returns the function that answers, and a record of the software used.

    settings_sent, from config/models.yaml, is all that we pass to generate(): the longest answer,
    without which transformers would stop after 20 tokens.
    """
    code = makers_code()
    sys.path.insert(0, str(code))  # their package is called "src"
    from src.audio_io import load_audio  # reads the song with torchcodec, which uses FFmpeg
    from src.modeling_moss_music import MossMusicModel
    from src.processing_moss_music import MossMusicProcessor
    from torchcodec._core import get_ffmpeg_library_versions

    # The makers' code leaves time markers off unless asked, although the model was trained with them.
    time_markers = True
    processor = MossMusicProcessor.from_pretrained(name, revision=revision, enable_time_marker=time_markers)
    model = MossMusicModel.from_pretrained(name, revision=revision, dtype="auto", device_map="cuda").eval()
    settings = model.generation_config
    end_tokens = settings.eos_token_id if isinstance(settings.eos_token_id, list) else [settings.eos_token_id]
    think_start, think_end = processor.tokenizer.convert_tokens_to_ids(["<think>", "</think>"])

    def answer(conversation: list[dict[str, Any]]) -> dict[str, Any]:
        parts = conversation[0]["content"]
        paths = [part["path"] for part in parts if part["type"] == "audio"]
        texts = [part["text"] for part in parts if part["type"] == "text"]
        if len(paths) != 1 or len(texts) != 1:  # their processor takes one text, and puts the audio before it
            raise ValueError(f"MOSS-Music is asked about one song with one text, not {len(paths)} and {len(texts)}.")
        song = load_audio(paths[0], sample_rate=processor.config.mel_sr)
        inputs = processor(text=texts[0], audios=[song]).to(model.device)
        inputs["audio_data"] = inputs["audio_data"].to(model.dtype)  # must match the weights' number format
        inputs["audio_input_mask"] = inputs["input_ids"] == processor.audio_token_id
        asked = int(inputs["input_ids"].shape[1])
        tokens = model.generate(**inputs, **settings_sent)[0].tolist()[asked:]
        reasoning, text = split_reasoning(tokens, think_start, think_end)
        return {
            "reasoning": processor.decode(reasoning, skip_special_tokens=True),
            "text": processor.decode(text, skip_special_tokens=True),
            "input_tokens": asked,
            "output_tokens": len(tokens),
            "reasoning_tokens": len(reasoning),
            # An answer that does not end with an end token was cut off at the length limit.
            "finish_reason": "STOP" if tokens[-1] in end_tokens else "MAX_TOKENS",
            "peak_gpu_memory_gb": peak_gpu_memory_gb(),
        }

    software = describe_software(model, settings, settings_sent)
    return answer, {**software, "moss_music_code": CODE_COMMIT, "time_markers": time_markers,
                    "ffmpeg": get_ffmpeg_library_versions()["ffmpeg_version"]}


def makers_code() -> Path:
    """The folder with the makers' code. Stops unless it is at the pinned commit, with no file changed."""
    folder = os.environ.get(CODE_VARIABLE, "")
    if not folder:
        raise ValueError(f"Set {CODE_VARIABLE} to the folder with the makers' code, e.g. in the machine config's setup lines.")

    def git(*args: str) -> str:
        result = subprocess.run(["git", "-C", folder, *args], capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"{CODE_VARIABLE}={folder}: git failed: {result.stderr.strip()}")
        return result.stdout.strip()

    commit = git("rev-parse", "HEAD")
    if commit != CODE_COMMIT:
        raise ValueError(f"{folder} is at commit {commit}, not {CODE_COMMIT}.")
    changed = git("status", "--porcelain", "--untracked-files=no")
    if changed:
        raise ValueError(f"{folder} has changed files:\n{changed}")
    return Path(folder).resolve()
