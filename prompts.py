from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any

from parser import ANSWER_PREFIX, RESERVED_COLUMNS
from schemas import ANSWER_COLUMNS, FIELD_TYPES, LAST_COLUMNS, REQUEST_COLUMNS, RUN_COLUMNS, PromptInstance, PromptSpec

_VARIABLE_PATTERN = re.compile(r"{{\s*([a-zA-Z0-9_]+)\s*}}")


def load_prompt_spec(path: str | Path) -> PromptSpec:
    import yaml

    spec_path = Path(path)
    raw_text = spec_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Prompt spec must be a mapping.")

    prompt_id = require_string(data, "prompt_id")
    kind = require_string(data, "kind")
    prompt_text = require_string(data, "prompt_text")
    response_schema = require_mapping(data, "response_schema")
    # With any other type, every value would count as right, also null.
    unknown = [f"{name}: {kind}" for name, kind in response_schema.items() if kind not in FIELD_TYPES]
    if unknown:
        raise ValueError(f"response_schema: the type must be one of {', '.join(FIELD_TYPES)}, not {', '.join(unknown)}")
    variables = data.get("variables") or {}

    if kind not in {"simple", "templated"}:
        raise ValueError(f"Unsupported prompt kind: {kind}")
    if kind == "simple" and variables:
        raise ValueError("Simple prompt specs must not define variables.")
    if kind == "simple" and _VARIABLE_PATTERN.search(prompt_text):
        raise ValueError(f"The prompt contains {_VARIABLE_PATTERN.search(prompt_text)[0]}, which is only filled in with kind: templated.")
    if kind == "templated":
        if not isinstance(variables, dict) or not variables:
            raise ValueError("Templated prompt specs must define variables.")
        for name, values in variables.items():
            # "joy" instead of [joy] would give one prompt per letter.
            if not isinstance(values, list) or not values or not all(isinstance(value, str) for value in values):
                raise ValueError(f"Prompt variable {name} must be a list of one or more texts, e.g. {name}: [joy, sadness]")
        validate_template_variables(prompt_text, variables)

    audio_position = data.get("audio_position", "before")
    if audio_position not in {"before", "after"}:
        raise ValueError("audio_position must be 'before' or 'after' the prompt text.")
    text_position = data.get("text_position", "before")
    if text_position not in {"before", "after"}:
        raise ValueError("text_position must be 'before' or 'after': where the transcription goes, relative to the prompt.")

    return PromptSpec(
        prompt_id=prompt_id,
        kind=kind,
        prompt_text=prompt_text,
        response_schema=response_schema,
        variables={key: list(value) for key, value in variables.items()},
        audio_position=audio_position,
        text_position=text_position,
    )


def expand_prompt_instances(spec: PromptSpec) -> list[PromptInstance]:
    if spec.kind == "simple":
        return [
            PromptInstance(
                prompt_id=spec.prompt_id,
                prompt_instance_id=f"{spec.prompt_id}__base",
                prompt_text=spec.prompt_text,
                response_schema=spec.response_schema,
                variables={},
                audio_position=spec.audio_position,
            )
        ]

    variable_names = list(spec.variables.keys())
    value_lists = [spec.variables[name] for name in variable_names]
    instances: list[PromptInstance] = []

    for values in itertools.product(*value_lists):
        variables = dict(zip(variable_names, values, strict=True))
        rendered = render_template(spec.prompt_text, variables)
        suffix = "__".join(f"{name}-{slugify(value)}" for name, value in variables.items())
        instances.append(
            PromptInstance(
                prompt_id=spec.prompt_id,
                prompt_instance_id=f"{spec.prompt_id}__{suffix}",
                prompt_text=rendered,
                response_schema=spec.response_schema,
                variables=variables,
                audio_position=spec.audio_position,
            )
        )

    return instances


def render_template(template: str, variables: dict[str, str]) -> str:
    rendered = template
    for name, value in variables.items():
        rendered = re.sub(r"{{\s*" + re.escape(name) + r"\s*}}", value, rendered)
    return rendered


def validate_template_variables(prompt_text: str, variables: dict[str, list[str]]) -> None:
    referenced = set(_VARIABLE_PATTERN.findall(prompt_text))
    declared = set(variables.keys())
    missing = referenced - declared
    extra = declared - referenced
    if missing:
        raise ValueError(f"Prompt template references undeclared variables: {sorted(missing)}")
    if extra:
        raise ValueError(f"Prompt spec declares unused variables: {sorted(extra)}")
    # Each variable becomes a results column; it must not replace one of ours
    # or look like a column from the model's answer.
    ours = {*RESERVED_COLUMNS, *REQUEST_COLUMNS, *RUN_COLUMNS, *ANSWER_COLUMNS, *LAST_COLUMNS}
    clashing = sorted(name for name in declared if name in ours or name.startswith(ANSWER_PREFIX))
    if clashing:
        raise ValueError(f"Prompt variable names clash with results columns: {clashing}. Rename them.")


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower())
    return slug.strip("-") or "value"


def require_string(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for {key}")
    return value


def require_mapping(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Expected non-empty mapping for {key}")
    return value
