"""Response Validator for NLP Explanation Safety.

Enforces:
1. Every numerical value appearing in the generated natural-language text must match a
   number present in the validated structured input payload (prevents hallucinated numbers).
2. Disallows unsupported causal assertions or false safety guarantees.
"""

from __future__ import annotations

import re
from typing import Any


FORBIDDEN_PHRASES = [
    "guaranteed safe",
    "completely safe",
    "zero risk of failure",
    "proven to cause",
    "100% certain",
    "will definitely not fail",
]


def _extract_numbers_from_obj(obj: Any) -> list[float]:
    nums: list[float] = []
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)):
        nums.append(float(obj))
    elif isinstance(obj, str):
        for tok in re.findall(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?", obj):
            nums.append(float(tok))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums.extend(_extract_numbers_from_obj(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            nums.extend(_extract_numbers_from_obj(v))
    return nums


def validate_explanation(text: str, structured_payload: dict[str, Any], allowed_constants: list[float] | None = None) -> dict[str, Any]:
    """Verify numerical fidelity and safety constraints of generated explanation text."""
    errors: list[str] = []
    lower_text = text.lower()

    for phrase in FORBIDDEN_PHRASES:
        if phrase in lower_text:
            errors.append(f"Forbidden unsupported claim detected: '{phrase}'")

    allowed_nums = _extract_numbers_from_obj(structured_payload)
    if allowed_constants:
        allowed_nums.extend(float(x) for x in allowed_constants)

    # Extract numeric tokens in prose (ignoring formatting noise)
    raw_tokens = re.findall(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?", text)
    unmatched: list[str] = []
    for tok in raw_tokens:
        val = float(tok)
        tol_fn = (lambda a: max(0.51, 0.015 * abs(a))) if "." not in tok else (lambda a: max(0.06, 0.015 * abs(a)))
        matched = any(abs(val - a) <= tol_fn(a) for a in allowed_nums)
        if not matched:
            unmatched.append(tok)

    if unmatched:
        errors.append(f"Unverified numerical values in explanation: {unmatched}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "checked_numbers": len(raw_tokens),
    }
