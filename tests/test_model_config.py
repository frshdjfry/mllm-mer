"""Tests of config/models.yaml and the checks model_config.py makes on it."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from model_config import ModelConfig, check_entry, load_model, load_models, on_own_gpu  # noqa: E402

VALID = {
    "backend": "flamingo", "model_name": "example/model", "revision": "abc123", "tested": False,
    "settings_sent": {}, "thoughts_returned": "unknown",
    "documented_defaults": {"temperature": 1.0, "top_p": 1.0, "top_k": 1, "thinking": "unknown",
                            "max_output_tokens": 10, "system_prompt": "unknown"},
    "limits": {"max_audio_seconds": 60}, "sources": ["https://example.com/model"], "checked": "2026-01-01",
    "price": {"sent_as": "batch", "input_text": 1, "input_audio": 1.5, "output": 6, "source": "https://example.com/price", "checked": "2026-01-01"},
}


class ModelsFileTest(unittest.TestCase):
    def test_every_agreed_model_is_listed_and_valid(self) -> None:
        self.assertEqual(set(load_models()), {
            "gemini-4-hydrogen", "gemini-4-neon", "gemini-helium", "gemini-4-carbon", "gemini-3.5-flash-lite",
            "gpt-6.3-astra",
            "qwen3.5-omni-plus-2026-03-15", "qwen3.8-omni-flash", "music-flamingo-2601-hf",
            "audio-flamingo-next-hf", "qwen3-omni-30b-a3b-instruct", "qwen3-omni-30b-a3b-thinking",
            "moss-music-8b-instruct", "moss-music-8b-thinking",
        })

    def test_the_models_on_our_own_gpu_are_pinned_to_one_version(self) -> None:
        for key, model in load_models().items():
            if on_own_gpu(model.backend):
                self.assertRegex(model.revision, r"^[0-9a-f]{40}$", key)  # not the name of a branch, which can change

    def test_only_the_open_thinking_model_of_qwen_gets_a_setting(self) -> None:
        sent = {key: model.settings_sent for key, model in load_models().items() if model.backend == "qwen-open"}
        self.assertEqual(sent, {"qwen3-omni-30b-a3b-instruct": {}, "qwen3-omni-30b-a3b-thinking": {"do_sample": True}})

    def test_entries_can_be_saved_in_run_info(self) -> None:
        for model in load_models().values():
            json.dumps(model.to_dict())

    def test_unknown_model_lists_the_valid_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "gemini-4-neon"):
            load_model("gemini-9")


class CheckEntryTest(unittest.TestCase):
    def test_a_model_we_run_ourselves_has_no_price(self) -> None:
        self.assertEqual(check_entry("example", {**VALID, "price": "none"}).price, "none")

    def test_the_record_of_a_run_made_before_prices_can_still_be_read(self) -> None:
        saved = check_entry("example", VALID).to_dict()
        del saved["price"]
        self.assertEqual(ModelConfig(**saved).price, {})

    def test_valid_entry_passes(self) -> None:
        self.assertEqual(check_entry("example", VALID).model_name, "example/model")

    def test_each_mistake_is_refused(self) -> None:
        mistakes = {
            "sampling setting": (lambda e: e["settings_sent"].update(temperature=1.0), "temperature"),
            "answer length": (lambda e: e["settings_sent"].update(max_new_tokens=1024), "max_new_tokens"),
            "setting of another backend": (lambda e: e["settings_sent"].update(include_thoughts=True), "include_thoughts"),
            "unknown backend": (lambda e: e.update(backend="other"), "backend"),
            "no pinned revision": (lambda e: e.pop("revision"), "revision"),
            "no source": (lambda e: e.update(sources=[]), "sources"),
            "bad date": (lambda e: e.update(checked="last week"), "checked"),
            "default left out": (lambda e: e["documented_defaults"].pop("thinking"), "thinking"),
            "no length limit": (lambda e: e["limits"].clear(), "max_audio_seconds"),
            "unquoted yes": (lambda e: e.update(thoughts_returned=True), "thoughts_returned"),
            "misspelt field": (lambda e: e.update(souces=[]), "souces"),
            "no price": (lambda e: e.pop("price"), "price"),
            "price without a date": (lambda e: e["price"].pop("checked"), "price"),
            "price that is not a number": (lambda e: e["price"].update(output="6"), "output"),
            "price of something else": (lambda e: e["price"].update(sent_as="fast"), "sent_as"),
            "missing field": (lambda e: e.pop("limits"), "limits"),
        }
        for name, (break_it, expected) in mistakes.items():
            with self.subTest(name):
                entry = copy.deepcopy(VALID)
                break_it(entry)
                with self.assertRaisesRegex(ValueError, expected):
                    check_entry("example", entry)


if __name__ == "__main__":
    unittest.main()
