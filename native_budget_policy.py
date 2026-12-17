"""Pure provider policy parsing, shared by runtime and startup checks."""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation


def typesafe_budget_models(raw: str) -> tuple[str, ...]:
    """Parse exact wire IDs sharing one verified input ceiling and tariff."""
    models = raw.split(",")
    if (len(set(models)) != len(models)
            or any(not model or len(model) > 256 or any(c.isspace() or ord(c) < 32 for c in model)
                   for model in models)):
        raise ValueError("TypeSafe budget requires distinct comma-separated model IDs.")
    return tuple(sorted(models))


def typesafe_budget_identity(raw: str) -> dict:
    """Retain the original single-ID signature and sign multi-ID grants separately."""
    models = typesafe_budget_models(raw)
    return {"model": models[0]} if len(models) == 1 else {"models": list(models)}


def native_model_policies(raw: str) -> list[dict]:
    """Validate explicitly priced OpenAI/Gemini models without importing the engine."""
    policies = json.loads(raw or "[]")
    if not isinstance(policies, list):
        raise ValueError("Native provider budget must be a JSON list")
    result, identities = [], set()
    fields = {"provider", "model", "input_usd_per_million", "output_usd_per_million",
              "max_input_tokens", "max_output_tokens"}
    for row in policies:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError("Native provider budget fields are incomplete or unknown")
        row = dict(row)
        model = row["model"]
        if (not isinstance(row["provider"], str) or row["provider"] not in {"openai", "gemini"} or not isinstance(model, str)
                or not model or len(model) > 256 or any(c.isspace() or ord(c) < 32 for c in model)):
            raise ValueError("Native provider budget requires an explicit provider/model")
        identity = (row["provider"], model)
        if identity in identities:
            raise ValueError("Duplicate native provider budget model")
        identities.add(identity)
        for field in ("max_input_tokens", "max_output_tokens"):
            if type(row[field]) is not int or not 0 < row[field] <= 100_000_000:
                raise ValueError("Native provider budget requires positive token limits")
        for field in ("input_usd_per_million", "output_usd_per_million"):
            try:
                value = Decimal(str(row[field]))
            except InvalidOperation as exc:
                raise ValueError("Invalid native provider tariff") from exc
            if not value.is_finite() or value <= 0:
                raise ValueError("Native provider budget requires positive tariff ceilings")
            row[field] = str(value)
        result.append(row)
    return sorted(result, key=lambda row: (row["provider"], row["model"]))
