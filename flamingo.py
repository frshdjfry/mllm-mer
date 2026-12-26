"""Loads NVIDIA's Flamingo models with Hugging Face transformers, and asks them.

Music Flamingo and Audio Flamingo Next: NVIDIA publishes both for the same transformers class.
gpu_runner.py starts this, and does everything that is the same for every model on a GPU of ours.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from gpu_runner import settings_used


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
