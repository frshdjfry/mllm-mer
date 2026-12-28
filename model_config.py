"""Open config/models.yaml, check it, and return the entry for one model.

The YAML file holds the information; this file only reads it. Every entry is
checked each time, so a mistake stops the program before anything is sent.
(registry.py is something else: the list of jobs that were submitted.)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

MODELS_PATH = Path(__file__).resolve().parent / "config" / "models.yaml"

# The only settings we may choose ourselves, per backend. Anything else, such as
# temperature, seed or answer length, stays at the vendor's default (docs/decisions.md, 2026-11-24).
ALLOWED_SETTINGS = {
    "vertex": {"include_thoughts"},
    "openai": {"reasoning_summary", "store", "prompt_cache_mode"},
    "qwen-closed": set(),
    "flamingo": set(),
    "qwen-open": {"do_sample"},  # Qwen's own file leaves out this switch (docs/decisions.md, 2026-12-25)
    "moss": {"max_new_tokens"},  # transformers would stop after 20 tokens (docs/decisions.md, 2026-12-28)
}
# Every entry must say something about each of these, even if only "unknown".
REQUIRED_DEFAULTS = {"temperature", "top_p", "top_k", "thinking", "max_output_tokens", "system_prompt"}
REQUIRED_FIELDS = {
    "backend", "model_name", "tested", "settings_sent", "thoughts_returned",
    "documented_defaults", "limits", "price", "sources", "checked",
}
# Backends whose name we changed. Records of earlier runs keep the old name (docs/decisions.md, 2026-12-24 and 26).
RENAMED_BACKENDS = {"music-flamingo": "flamingo", "qwen": "qwen-closed"}
# Backends whose models run on a GPU of ours. The other backends are vendors, who run the model themselves.
OWN_GPU_BACKENDS = {"flamingo", "moss", "qwen-open"}
PRICE_FIELDS = {"sent_as", "input_text", "input_audio", "output", "source", "checked"}
OPTIONAL_FIELDS = {"revision"}


@dataclass(frozen=True)
class ModelConfig:
    key: str  # the name used in config/models.yaml and for --model
    backend: str
    model_name: str
    revision: str
    tested: bool
    settings_sent: dict[str, Any]
    thoughts_returned: str
    documented_defaults: dict[str, Any]
    limits: dict[str, Any]
    sources: list[str]
    checked: str
    price: dict[str, Any] | str = field(default_factory=dict)  # empty for runs made before 2026-12-20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_model(key: str, path: Path = MODELS_PATH) -> ModelConfig:
    """The checked entry for one model."""
    models = load_models(path)
    if key not in models:
        raise ValueError(f"Unknown model {key!r}. Models in {path.name}: {', '.join(sorted(models))}")
    return models[key]


def load_models(path: Path = MODELS_PATH) -> dict[str, ModelConfig]:
    """Every entry in the file, checked."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    entries = data.get("models") if isinstance(data, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{path.name} must contain a 'models' mapping with at least one model.")
    return {key: check_entry(key, entry) for key, entry in entries.items()}


def current_backend(name: str) -> str:
    """The name we use now for a backend that a saved record names."""
    return RENAMED_BACKENDS.get(name, name)


def on_own_gpu(name: str) -> bool:
    """Does this backend's model run on a GPU of ours? The name may come from an old record."""
    return current_backend(name) in OWN_GPU_BACKENDS


def check_entry(key: str, entry: Any) -> ModelConfig:
    def require(ok: bool, message: str) -> None:
        if not ok:
            raise ValueError(f"models.yaml, {key}: {message}")

    require(isinstance(entry, dict), "must be a mapping")
    missing = REQUIRED_FIELDS - set(entry)
    unexpected = set(entry) - REQUIRED_FIELDS - OPTIONAL_FIELDS
    require(not missing, f"missing {sorted(missing)}")
    require(not unexpected, f"unexpected fields {sorted(unexpected)}")
    for name in ("settings_sent", "documented_defaults", "limits"):
        require(isinstance(entry[name], dict), f"{name} must be a mapping")

    backend = entry["backend"]
    require(backend in ALLOWED_SETTINGS, f"backend must be one of {sorted(ALLOWED_SETTINGS)}")
    refused = set(entry["settings_sent"]) - ALLOWED_SETTINGS[backend]
    require(not refused, f"settings_sent may not contain {sorted(refused)}: these stay at the vendor's default")
    require(not on_own_gpu(backend) or bool(entry.get("revision")), "open-weight models need a pinned revision")

    require(isinstance(entry["model_name"], str) and bool(entry["model_name"]), "model_name must be text")
    require(isinstance(entry["tested"], bool), "tested must be true or false")
    # An unquoted yes/no in YAML becomes True/False, hence the quotes in the file.
    require(entry["thoughts_returned"] in ("yes", "no", "unknown"), 'thoughts_returned must be "yes", "no" or unknown')
    undocumented = REQUIRED_DEFAULTS - set(entry["documented_defaults"])
    require(not undocumented, f"documented_defaults is missing {sorted(undocumented)} (write unknown if the docs don't say)")
    seconds = entry["limits"].get("max_audio_seconds")
    require(type(seconds) in (int, float) and seconds > 0, "limits needs max_audio_seconds, a number above 0")

    sources = entry["sources"]
    require(isinstance(sources, list) and bool(sources) and all(str(s).startswith("https://") for s in sources),
            "sources must list at least one https:// page")
    checked = as_date(entry["checked"], require)

    price = entry["price"]
    if price != "none":
        require(isinstance(price, dict) and set(price) == PRICE_FIELDS, f"price must be none, or have exactly {sorted(PRICE_FIELDS)}")
        for name in ("input_text", "input_audio", "output"):
            require(type(price[name]) in (int, float) and price[name] >= 0, f"price: {name} must be a number")
        require(price["sent_as"] in ("batch", "standard"), "price: sent_as must be batch or standard")
        require(str(price["source"]).startswith("https://"), "price: source must be an https:// page")
        price = {**price, "checked": as_date(price["checked"], require)}

    return ModelConfig(key=key, **{**entry, "revision": entry.get("revision", ""), "checked": checked, "price": price})


def as_date(value: Any, require: Callable[[bool, str], None]) -> str:
    try:
        date.fromisoformat(str(value))
    except ValueError:
        require(False, f"checked must be a date like 2026-12-18, not {str(value)!r}")
    return str(value)
