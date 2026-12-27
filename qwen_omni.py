"""Loads Qwen's open models with Hugging Face transformers, and asks them.

Qwen3-Omni-30B-A3B-Instruct answers directly. Qwen3-Omni-30B-A3B-Thinking writes its reasoning first.
gpu_runner.py starts this, and does everything that is the same for every model on a GPU of ours.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gpu_runner import describe_software, peak_gpu_memory_gb


def load_model(
    name: str, revision: str, settings_sent: dict[str, Any],
) -> tuple[Callable[[list[dict[str, Any]]], dict[str, Any]], dict[str, Any]]:
    """Load the pinned model once. Returns the function that answers, and a record of the software used.

    generate() does not apply this model's settings file by itself, so we pass on what the file says
    (docs/decisions.md, 2026-12-25). settings_sent, from config/models.yaml, is all that we add.
    """
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor, Qwen3OmniMoeForConditionalGeneration

    processor = AutoProcessor.from_pretrained(name, revision=revision)
    # Without the part that speaks: Instruct has one, of about 10 GB. Only on the GPU: a model that does not fit then
    # stops with an error, instead of running very slowly with a part of it outside the GPU.
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        name, revision=revision, device_map="cuda", dtype="auto", enable_audio_output=False)
    published = text_settings(Path(hf_hub_download(name, "generation_config.json", revision=revision)))
    passed = {f"thinker_{setting}": value for setting, value in {**published, **settings_sent}.items()}
    # Where we pass nothing, generate() has two values of its own.
    built_in = {setting: inspect.signature(model.generate).parameters[setting].default
                for setting in ("thinker_max_new_tokens", "thinker_eos_token_id")}
    applied = {setting.removeprefix("thinker_"): value for setting, value in {**built_in, **passed}.items()}
    think_start, think_end = processor.tokenizer.convert_tokens_to_ids(["<think>", "</think>"])

    def answer(conversation: list[dict[str, Any]]) -> dict[str, Any]:
        inputs = processor.apply_chat_template(
            [conversation], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(model.device, dtype=model.dtype)  # audio features must match the weights' dtype; token ids are not cast
        asked = int(inputs.input_ids.shape[1])
        tokens = model.generate(**inputs, **passed)[0].tolist()[asked:]
        reasoning, text = split_reasoning(tokens, think_start, think_end)
        return {
            "reasoning": processor.tokenizer.decode(reasoning, skip_special_tokens=True),
            "text": processor.tokenizer.decode(text, skip_special_tokens=True),
            "input_tokens": asked,
            "output_tokens": len(tokens),
            "reasoning_tokens": len(reasoning),
            # An answer that does not end with the end token was cut off at the length limit.
            "finish_reason": "STOP" if tokens[-1] == applied["eos_token_id"] else "MAX_TOKENS",
            "peak_gpu_memory_gb": peak_gpu_memory_gb(),
        }

    # The thinker is the part of the model that writes the text.
    return answer, describe_software(model, model.thinker.generation_config, applied)


def text_settings(path: Path) -> dict[str, Any]:
    """What the model's generation_config.json says about text. Its talker_ settings are about speech."""
    settings = json.loads(path.read_text(encoding="utf-8"))
    return {name: value for name, value in settings.items() if not name.startswith("talker_")}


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
