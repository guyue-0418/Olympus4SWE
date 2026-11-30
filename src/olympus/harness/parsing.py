"""Pure deterministic JSON extraction, schema-key stripping, and turn control exceptions."""

from __future__ import annotations

import json
import re
from contextlib import suppress
from typing import Any

from pydantic import BaseModel

_OUTER_FENCE_RE = re.compile(r"^\s*```(?:json|[a-zA-Z0-9_-]+)?\s*\n(.*)\n```\s*$", re.DOTALL)
_FENCE_RE = re.compile(r"```([a-zA-Z0-9_-]*)\s*\n?(.*?)\n?```", re.DOTALL)
_LINE_OBJECT_RE = re.compile(r"(?m)^(?:\{|\[)")
_SCHEMA_META_KEYS = frozenset(
    {
        "$schema",
        "$comment",
        "$id",
        "$defs",
        "$ref",
        "$anchor",
        "$vocabulary",
        "$dynamicRef",
        "$dynamicAnchor",
    }
)


class TurnCancelledError(RuntimeError):
    """Raised when an active external driver turn is cancelled."""

    def __init__(self, message: str = "cancelled", *, last_result: Any = None) -> None:
        super().__init__(message)
        self.last_result = last_result


class BudgetExhaustedError(RuntimeError):
    """Raised when an explicit local budget cap prevents reserving another LLM call."""


def strip_schema_meta_keys(value: Any) -> Any:
    """Recursively drop JSON Schema metadata keys while keeping extra='forbid' strictness."""
    if isinstance(value, dict):
        return {
            key: strip_schema_meta_keys(val)
            for key, val in value.items()
            if not (isinstance(key, str) and (key in _SCHEMA_META_KEYS or key.startswith("$")))
        }
    if isinstance(value, list):
        return [strip_schema_meta_keys(item) for item in value]
    return value


def _is_valid_json(candidate: str) -> bool:
    if not candidate:
        return False
    with suppress(json.JSONDecodeError):
        json.loads(candidate)
        return True
    return False


def _largest_decodable_json(text: str) -> str | None:
    """Return the longest top-level JSON object/array span cleanly decodable from text."""
    decoder = json.JSONDecoder()
    best: str | None = None
    idx = 0
    length = len(text)
    while idx < length:
        if text[idx] in ("{", "["):
            try:
                obj, end = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                idx += 1
                continue
            if isinstance(obj, (dict, list)):
                candidate = text[idx:end]
                if best is None or len(candidate) >= len(best):
                    best = candidate
            idx = end
            continue
        idx += 1
    return best


def extract_json_payload(raw_text: str) -> str:
    """Extract outer JSON without letting inline prose dicts or inner code fences hijack it."""
    stripped = raw_text.strip()
    if not stripped:
        return ""
    if _is_valid_json(stripped):
        return stripped
    outer_match = _OUTER_FENCE_RE.match(stripped)
    if outer_match:
        outer_body = outer_match.group(1).strip()
        if _is_valid_json(outer_body):
            return outer_body
    largest = _largest_decodable_json(stripped)
    if largest is not None:
        return largest
    fences = [(m.group(1).lower(), m.group(2).strip()) for m in _FENCE_RE.finditer(stripped)]
    for tag, body in fences:
        if tag in ("", "json") and _is_valid_json(body):
            return body
    if outer_match:
        return outer_match.group(1).strip()
    if not stripped.startswith(("{", "[")):
        line_start = _LINE_OBJECT_RE.search(stripped)
        if line_start is not None:
            return stripped[line_start.start() :]
        for tag, body in fences:
            if tag in ("", "json"):
                return body
    start_obj = stripped.find("{")
    end_obj = stripped.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        return stripped[start_obj : end_obj + 1]
    return stripped


def parse_model_json[T: BaseModel](raw_text: str, model_cls: type[T]) -> T:
    """Extract JSON, strip schema meta-keys ($comment/$schema), and validate strictly."""
    candidate = extract_json_payload(raw_text)
    data = strip_schema_meta_keys(json.loads(candidate))
    return model_cls.model_validate(data)


__all__ = [
    "BudgetExhaustedError",
    "TurnCancelledError",
    "extract_json_payload",
    "parse_model_json",
    "strip_schema_meta_keys",
]
