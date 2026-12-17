"""
Model synchronization services for the Gran Sabio LLM admin UI.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import aiohttp

import context_budget
import json_utils as json
from local_endpoint_registry import (
    LocalInferenceEndpoint,
    endpoint_url,
    normalize_endpoint_base_url,
)
from services.model_vision_metadata import (
    api_image_support,
    fetch_gemini_vision_metadata,
    fetch_openai_vision_metadata,
)

logger = logging.getLogger(__name__)
from ai_runtime.parameters import (
    KIMI_FIXED_SAMPLING_PARAMETER_POLICY,
    is_kimi_fixed_sampling_model,
)

MODEL_SPECS_PATH = Path(__file__).resolve().parent.parent / "model_specs.json"
MODEL_SPECS_BACKUP_DIR = Path(__file__).resolve().parent.parent / "backups"

# Serializes every read-modify-write of model_specs.json in this process so a
# background ``mark_model_context_suspect`` and a UI-driven sync/delete/toggle
# never interleave and clobber each other (lost-update protection). Reentrant so
# the sync flows may hold it across ``load_specs`` -> ``_write_specs_atomic``
# (which re-acquires it) without deadlocking. In-process only, matching the
# existing single-process design.
_SPECS_WRITE_LOCK = threading.RLock()
SUPPORTED_SYNC_PROVIDERS = (
    "openrouter",
    "xai",
    "openai",
    "anthropic",
    "google",
    "minimax",
    "moonshot",
    "ollama",
    "llamacpp",
)
FULL_SYNC_PROVIDERS = {"openrouter", "xai", "ollama"}
DISCOVERY_SYNC_PROVIDERS = {"openai", "anthropic", "google", "minimax", "moonshot", "llamacpp"}
OPENAI_MODEL_LIST_URL = "https://api.openai.com/v1/models"
ANTHROPIC_MODEL_LIST_URL = "https://api.anthropic.com/v1/models"
XAI_LANGUAGE_MODELS_URL = "https://api.x.ai/v1/language-models"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
GOOGLE_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
MINIMAX_MODELS_URL = "https://api.minimax.io/v1/models"
MOONSHOT_MODELS_URL = "https://api.moonshot.ai/v1/models"
OLLAMA_MODEL_LIST_SOURCE = "local/ollama"
OLLAMA_DEFAULT_CONTEXT_WINDOW = 32768
OLLAMA_DEFAULT_OUTPUT_TOKENS = 8192
OLLAMA_CAPABILITY_MAP = {
    "completion": "text",
    "vision": "vision",
    "thinking": "reasoning",
    "embedding": "embeddings",
    "tools": "tool_calling",
    "decision": "decision",
}
LLAMACPP_MODEL_LIST_SOURCE = "local/llama.cpp"
ANTHROPIC_API_VERSION = "2023-06-01"
REMOTE_JSON_HEADERS = {
    "Accept": "application/json",
    "Accept-Encoding": "gzip, deflate",
}


class ModelSyncError(RuntimeError):
    """Raised when model sync cannot continue safely."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _review_description(description: str) -> str:
    """Keep the discovery preview and saved description identical for the admin diff."""
    notice = "Review metadata before relying on it in production."
    return description if notice in description else f"{description} {notice}".strip()


def _apply_image_support(entry: dict[str, Any], supported: bool | None, *, source: str, source_url: str, modality: str = "image") -> None:
    """Keep legacy capability tags and the capability registry in agreement."""
    if supported is None:
        return
    tag = "vision" if modality == "image" else "audio"
    capability = "vision_input" if modality == "image" else "audio_input"
    capabilities = [cap for cap in entry.get("capabilities", []) if str(cap).lower() != tag]
    if supported:
        capabilities.append(tag)
    entry["capabilities"] = _dedupe_strings(capabilities)
    provider_caps = dict(entry.get("provider_capabilities") or {})
    provider_caps[capability] = {
        "support": "supported" if supported else "unsupported",
        "source": source,
        "source_url": source_url,
        "verified_at": _utc_now_iso(),
    }
    entry["provider_capabilities"] = provider_caps


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _iso_from_unix_timestamp(value: Any) -> str | None:
    if value in (None, "", 0):
        return None
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _listed_price_per_million_from_token_price(value: Any) -> float | None:
    """Per-million rate for a listed per-token price; ``None`` when none is listed.

    A catalog that lists no rate for a token category must not produce one:
    cost estimation treats a missing rate as an unknown price, never as free.
    OpenRouter lists ``-1`` for router models priced per routed request
    (``openrouter/auto`` and the like); that sentinel is not a rate either.
    """
    if value is None or isinstance(value, bool) or (isinstance(value, str) and not value.strip()):
        return None
    try:
        raw_value = float(value)
    except (TypeError, ValueError):
        return None
    if raw_value < 0:
        return None
    return round(raw_value * 1_000_000, 4)


def _listed_rate_per_million(value: Any) -> float | None:
    """Round a catalog per-million rate; ``None`` when the entry has none."""
    if value is None or isinstance(value, bool):
        return None
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return None
    if rate < 0:
        return None
    return round(rate, 4)


# OpenRouter per-token price keys and the catalog per-million keys they feed.
# Every rate is written only when OpenRouter lists it; none is ever invented.
OPENROUTER_PRICING_FIELDS = (
    ("prompt", "input_per_million"),
    ("completion", "output_per_million"),
    ("input_cache_read", "cached_input_per_million"),
    ("input_cache_write", "cache_write_per_million"),
)
PRICING_RATE_KEYS = tuple(local_key for _remote_key, local_key in OPENROUTER_PRICING_FIELDS) + ("audio_input_per_million",)


def openrouter_pricing_from_remote(pricing: Mapping[str, Any] | None) -> dict[str, Any]:
    """Map one OpenRouter ``pricing`` object to the catalog's per-million block.

    ``input_per_million`` (``prompt``), ``output_per_million`` (``completion``),
    ``cached_input_per_million`` (``input_cache_read``) and
    ``cache_write_per_million`` (``input_cache_write``) are copied only when
    OpenRouter lists a rate; an unlisted rate or the ``-1`` dynamic-pricing
    sentinel leaves the key out, so ``UsageTracker._estimate_cost`` reports the
    cost as unknown instead of free. The first ``overrides`` entry carrying
    ``min_prompt_tokens`` becomes the ``long_context`` block that
    ``_estimate_cost`` applies when ``input_tokens`` exceeds ``threshold_tokens``;
    its rates follow the same rule, and an override listing no rate at all is
    dropped. OpenRouter names the first prompt size the override may apply to,
    so a prompt of exactly ``threshold_tokens`` tokens is estimated at the base
    rate.
    """
    pricing = pricing or {}
    result: dict[str, Any] = {}
    for remote_key, local_key in OPENROUTER_PRICING_FIELDS:
        rate = _listed_price_per_million_from_token_price(pricing.get(remote_key))
        if rate is not None:
            result[local_key] = rate
    if "request" in pricing:
        result["per_request"] = _request_price(pricing["request"])
    overrides = pricing.get("overrides")
    if isinstance(overrides, list):
        for override in overrides:
            if not isinstance(override, Mapping):
                continue
            threshold_tokens = _safe_int(override.get("min_prompt_tokens"), 0)
            if threshold_tokens <= 0:
                continue
            long_context: dict[str, Any] = {"threshold_tokens": threshold_tokens}
            for remote_key, local_key in OPENROUTER_PRICING_FIELDS:
                rate = _listed_price_per_million_from_token_price(override.get(remote_key))
                if rate is not None:
                    long_context[local_key] = rate
            if len(long_context) > 1:
                result["long_context"] = long_context
            break
    return result


def _request_price(value: Any) -> float | None:
    """Preserve per-request USD precision and unknown/dynamic prices."""
    if isinstance(value, bool):
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) and price >= 0 else None


def _normalize_pricing_block(pricing: Mapping[str, Any] | None) -> dict[str, Any]:
    """Round a catalog pricing block for persistence without losing rate keys.

    Each rate (base input/output, cache read/write) is written when the synced
    or curated entry lists it and left out otherwise, and the ``long_context``
    block survives with the same rule, so a re-sync never strips prices that
    ``UsageTracker._estimate_cost`` needs and never turns an unknown price into
    a free one.
    """
    pricing = pricing or {}
    normalized: dict[str, Any] = {}
    if "per_request" in pricing:
        normalized["per_request"] = _request_price(pricing["per_request"])
    for key in PRICING_RATE_KEYS:
        rate = _listed_rate_per_million(pricing.get(key))
        if rate is not None:
            normalized[key] = rate
    long_context = pricing.get("long_context")
    if isinstance(long_context, Mapping):
        threshold_tokens = _safe_int(long_context.get("threshold_tokens"), 0)
        if threshold_tokens > 0:
            block: dict[str, Any] = {"threshold_tokens": threshold_tokens}
            for key in PRICING_RATE_KEYS:
                rate = _listed_rate_per_million(long_context.get(key))
                if rate is not None:
                    block[key] = rate
            if len(block) > 1:
                normalized["long_context"] = block
    return normalized


def _price_per_million_from_cents_per_100m(value: Any) -> float:
    raw_value = _safe_float(value, default=0.0)
    if raw_value <= 0:
        return 0.0
    return round(raw_value / 10_000, 4)


def _dedupe_strings(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = str(value).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def _parameter_constraints_for_model(provider: str, model_id: str) -> dict[str, Any]:
    """Return provider/model parameter constraints persisted into model specs."""

    if is_kimi_fixed_sampling_model(provider, model_id):
        return {
            name: dict(policy)
            for name, policy in KIMI_FIXED_SAMPLING_PARAMETER_POLICY.items()
        }
    return {}


def _remote_json_headers(extra_headers: dict[str, str] | None = None) -> dict[str, str]:
    headers = dict(REMOTE_JSON_HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    return headers


def _nested_lookup(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload and payload.get(key) not in (None, ""):
            return payload.get(key)
    raw_payload = payload.get("raw")
    if isinstance(raw_payload, dict):
        for key in keys:
            if key in raw_payload and raw_payload.get(key) not in (None, ""):
                return raw_payload.get(key)
    return None


def _title_case_model_name(model_id: str) -> str:
    parts = re.split(r"[-_/]+", model_id)
    pretty_parts: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.lower() in {"gpt", "xai", "api", "ui"}:
            pretty_parts.append(part.upper())
            continue
        if part.lower() == "claude":
            pretty_parts.append("Claude")
            continue
        if part.lower() == "grok":
            pretty_parts.append("Grok")
            continue
        if part.isdigit():
            pretty_parts.append(part)
            continue
        pretty_parts.append(part[:1].upper() + part[1:])
    return " ".join(pretty_parts) or model_id


def _normalize_model_hint(provider: str, model_id: str) -> str:
    normalized = model_id.strip().lower()
    if provider == "openai":
        normalized = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", normalized)
        normalized = normalized.replace("-latest", "")
    elif provider == "anthropic":
        normalized = re.sub(r"-\d{8}$", "", normalized)
    return normalized


def _normalize_ollama_host(host: Any) -> str:
    return normalize_endpoint_base_url("ollama", host) if str(host or "").strip() else ""


def _ollama_api_url(host: Any, endpoint: str) -> str:
    base_url = _normalize_ollama_host(host)
    if not base_url:
        return ""
    return f"{base_url}/api/{endpoint.strip('/')}"


def _normalize_openai_compatible_base_url(host: Any) -> str:
    """Normalize an OpenAI-compatible server URL to its ``/v1`` base path."""

    return normalize_endpoint_base_url("openai_compatible", host) if str(host or "").strip() else ""


def _llamacpp_urls(base_url: Any) -> dict[str, str]:
    """Build llama.cpp's read-only discovery URLs from an OpenAI-compatible base."""

    api_base = _normalize_openai_compatible_base_url(base_url)
    if not api_base:
        return {}
    server_base = api_base[:-3] if api_base.endswith("/v1") else api_base
    return {
        "health": f"{server_base}/health",
        "models": f"{api_base}/models",
        "props": f"{server_base}/props",
        "slots": f"{server_base}/slots",
    }


def _ollama_description(model_id: str, details: dict[str, Any]) -> str:
    extras = []
    parameter_size = str(details.get("parameter_size") or "").strip()
    quantization = str(details.get("quantization_level") or "").strip()
    if parameter_size:
        extras.append(parameter_size)
    if quantization:
        extras.append(f"{quantization} quantization")
    suffix = f" ({', '.join(extras)})" if extras else ""
    return f"{model_id} running locally via Ollama{suffix}."


def _is_openai_text_candidate(model_id: str) -> bool:
    lowered = model_id.lower()
    if lowered.startswith("gpt-live-"):  # Live sessions only, no Responses or Chat Completions.
        return False
    if any(
        marker in lowered
        for marker in (
            "whisper",
            "tts",
            "transcribe",
            "embedding",
            "moderation",
            "image",
            "realtime",
            "search",
        )
    ):
        return False

    prefixes = (
        "gpt-",
        "gpt-oss-",
        "o1",
        "o3",
        "o4",
        "codex-",
    )
    return lowered.startswith(prefixes)


def _is_google_text_candidate(model: dict) -> bool:
    """Include generation and native decision models advertised by Google."""
    methods = model.get("supportedGenerationMethods", [])
    return "generateContent" in methods or "createDecision" in methods


def _capabilities_from_input_modalities(input_modalities: Iterable[Any]) -> list[str]:
    capabilities = ["text"]
    modalities = {str(modality).strip().lower() for modality in input_modalities if str(modality).strip()}
    if "image" in modalities:
        capabilities.append("vision")
    if "audio" in modalities:
        capabilities.append("audio")
    return _dedupe_strings(capabilities)


def _context_length_from_remote(model: dict[str, Any], fallback: int = 0) -> int:
    for key in (
        "context_length",
        "max_context_length",
        "max_prompt_length",
        "input_token_limit",
        "input_tokens",
    ):
        value = _safe_int(model.get(key))
        if value > 0:
            return value
    return fallback


def _output_length_from_remote(model: dict[str, Any], fallback: int = 0) -> int:
    for key in (
        "max_completion_tokens",
        "output_tokens",
        "max_output_tokens",
        "max_generated_tokens",
        "completion_token_limit",
    ):
        value = _safe_int(model.get(key))
        if value > 0:
            return value
    return fallback


# Token-limit provenance values recorded in sync_metadata. "provider_api" is
# used only when the token value truly came from the remote API; template /
# hardcoded / context//4 fallbacks are "inferred"; Ollama is "local_config".
TOKEN_PROVENANCE_PROVIDER_API = "provider_api"
TOKEN_PROVENANCE_INFERRED = "inferred"
TOKEN_PROVENANCE_LOCAL_CONFIG = "local_config"


def _default_token_provenance(provider: str) -> str:
    """Fail-closed default when a remote payload carried no provenance hint."""

    if provider == "ollama":
        return TOKEN_PROVENANCE_LOCAL_CONFIG
    return TOKEN_PROVENANCE_INFERRED


class ModelSyncService:
    """Coordinates provider fetch, diff, and sync workflows."""

    def __init__(self, config: Any, logger: Any, specs_path: Path | None = None):
        self.config = config
        self.logger = logger
        # Releases may link the mutable catalog into private shared storage.
        # Atomic replacement must target that file, not replace the release link.
        self.specs_path = (specs_path or MODEL_SPECS_PATH).resolve()
        self.backup_dir = MODEL_SPECS_BACKUP_DIR

    def get_sync_mode(self, provider: str) -> str:
        if provider in FULL_SYNC_PROVIDERS:
            return "full"
        if provider in DISCOVERY_SYNC_PROVIDERS:
            return "discovery-assisted"
        raise ModelSyncError(f"Unsupported sync provider '{provider}'.")

    def load_specs(self) -> dict[str, Any]:
        with open(self.specs_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _get_provider_specs(self, specs: dict[str, Any], provider: str) -> dict[str, dict[str, Any]]:
        return dict(specs.get("model_specifications", {}).get(provider, {}) or {})

    def get_local_catalog(self) -> dict[str, Any]:
        specs = self.load_specs()
        providers = specs.get("model_specifications", {}) or {}
        models: list[dict[str, Any]] = []
        provider_counts: dict[str, int] = {}
        needs_review = 0

        for provider, provider_models in providers.items():
            provider_counts[provider] = len(provider_models)
            for key, model_data in provider_models.items():
                sync_meta = model_data.get("sync_metadata", {}) or {}
                status = "local_only"
                if sync_meta.get("needs_review"):
                    status = "needs_review"
                    needs_review += 1
                elif sync_meta.get("managed_by_ui"):
                    status = "synced"

                try:
                    resolution = context_budget.resolve_token_limits(key)
                    curated = resolution.provenance == "manual_curated"
                    stale = bool(resolution.stale)
                except Exception:
                    curated = False
                    stale = False

                models.append(
                    {
                        "provider": provider,
                        "key": key,
                        "model_id": model_data.get("model_id", key),
                        "id": model_data.get("model_id", key),
                        "name": model_data.get("name", key),
                        "description": model_data.get("description", ""),
                        "context_window": model_data.get("context_window", model_data.get("input_tokens", 0)),
                        "input_tokens": model_data.get("input_tokens", model_data.get("context_window", 0)),
                        "output_tokens": model_data.get("output_tokens", 0),
                        "capabilities": model_data.get("capabilities", []),
                        "provider_capabilities": model_data.get("provider_capabilities", {}),
                        "supported_parameters": model_data.get("supported_parameters", []),
                        "parameter_constraints": model_data.get("parameter_constraints", {}),
                        "pricing": model_data.get("pricing", {}),
                        "verified_at": model_data.get("verified_at"),
                        "source": model_data.get("source"),
                        "source_status": status,
                        "status": status,
                        "sync_mode": sync_meta.get("sync_mode"),
                        "remote_created_at": sync_meta.get("remote_created_at"),
                        "created_at": sync_meta.get("remote_created_at"),
                        "enabled": model_data.get("enabled", True),
                        "context_suspect": bool(sync_meta.get("context_suspect")),
                        "token_limits_provenance": sync_meta.get("token_limits_provenance"),
                        "curated": curated,
                        "stale": stale,
                    }
                )

        models.sort(key=lambda item: (item["provider"], item["name"].lower(), item["key"].lower()))
        return {
            "providers": sorted(provider_counts.keys()),
            "models": models,
            "stats": {
                "total_models": len(models),
                "needs_review": needs_review,
                "provider_counts": provider_counts,
            },
            "routing_default_path": getattr(self.config, "LLM_ROUTING_DEFAULT_PATH", None),
        }

    async def fetch_remote_models(self, provider: str) -> dict[str, Any]:
        provider = provider.strip().lower()
        if provider not in SUPPORTED_SYNC_PROVIDERS:
            raise ModelSyncError(f"Unsupported provider '{provider}'.")

        fetchers = {
            "openrouter": self._fetch_openrouter_remote,
            "xai": self._fetch_xai_remote,
            "openai": self._fetch_openai_remote,
            "anthropic": self._fetch_anthropic_remote,
            "google": self._fetch_google_remote,
            "minimax": self._fetch_minimax_remote,
            "moonshot": self._fetch_moonshot_remote,
            "ollama": self._fetch_ollama_remote,
            "llamacpp": self._fetch_llamacpp_remote,
        }
        remote_models = await fetchers[provider]()
        merged = self._merge_remote_with_local(provider, remote_models)
        return {
            "provider": provider,
            "sync_mode": self.get_sync_mode(provider),
            "models": merged,
            "enabled_models": [item["key"] for item in merged if item.get("exists_locally")],
            "stats": {
                **self._summarize_remote_models(merged),
                "fetched_at": _utc_now_iso(),
            },
        }

    async def discover_local_endpoint(
        self, endpoint: LocalInferenceEndpoint
    ) -> list[dict[str, Any]]:
        """Read the models served by one registered endpoint without catalog sync.

        This is intentionally separate from ``fetch_remote_models``: admission
        must never rewrite ``model_specs.json`` merely to verify a live route.
        Every returned model carries the endpoint identity that announced it.
        """

        headers = _remote_json_headers(endpoint.authorization_header())
        timeout = aiohttp.ClientTimeout(total=8)
        async with aiohttp.ClientSession() as session:
            if endpoint.adapter == "ollama":
                return await self._discover_ollama_endpoint(session, endpoint, headers, timeout)
            if endpoint.adapter == "llamacpp":
                return await self._discover_llamacpp_endpoint(session, endpoint, headers, timeout)
            if endpoint.adapter == "openai_compatible":
                return await self._discover_openai_compatible_endpoint(
                    session, endpoint, headers, timeout
                )
        raise ModelSyncError(f"Unsupported local endpoint adapter '{endpoint.adapter}'.")

    @staticmethod
    async def _endpoint_json(
        session: aiohttp.ClientSession,
        url: str,
        headers: dict[str, str],
        timeout: aiohttp.ClientTimeout,
        endpoint: LocalInferenceEndpoint,
    ) -> Any:
        try:
            async with session.get(
                url,
                headers=headers,
                timeout=timeout,
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise ModelSyncError(
                        f"Endpoint '{endpoint.endpoint_id}' discovery failed at {url}: {await response.text()}"
                    )
                return await response.json()
        except ModelSyncError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
            raise ModelSyncError(
                f"Endpoint '{endpoint.endpoint_id}' is not reachable at {url}: {exc}"
            ) from exc

    async def _discover_ollama_endpoint(
        self,
        session: aiohttp.ClientSession,
        endpoint: LocalInferenceEndpoint,
        headers: dict[str, str],
        timeout: aiohttp.ClientTimeout,
    ) -> list[dict[str, Any]]:
        await self._endpoint_json(session, endpoint_url(endpoint, "api/version"), headers, timeout, endpoint)
        collection = "ps" if endpoint.availability == "loaded" else "tags"
        payload = await self._endpoint_json(
            session, endpoint_url(endpoint, f"api/{collection}"), headers, timeout, endpoint
        )
        models = payload.get("models", []) if isinstance(payload, dict) else []
        if not isinstance(models, list):
            raise ModelSyncError(
                f"Endpoint '{endpoint.endpoint_id}' returned an invalid Ollama /api/{collection} payload."
            )
        return self._endpoint_model_records(endpoint, models)

    async def _discover_openai_compatible_endpoint(
        self,
        session: aiohttp.ClientSession,
        endpoint: LocalInferenceEndpoint,
        headers: dict[str, str],
        timeout: aiohttp.ClientTimeout,
    ) -> list[dict[str, Any]]:
        payload = await self._endpoint_json(
            session, endpoint_url(endpoint, "models"), headers, timeout, endpoint
        )
        models = payload.get("data", []) if isinstance(payload, dict) else []
        if not isinstance(models, list):
            raise ModelSyncError(f"Endpoint '{endpoint.endpoint_id}' returned an invalid /v1/models payload.")
        return self._endpoint_model_records(endpoint, models)

    async def _discover_llamacpp_endpoint(
        self,
        session: aiohttp.ClientSession,
        endpoint: LocalInferenceEndpoint,
        headers: dict[str, str],
        timeout: aiohttp.ClientTimeout,
    ) -> list[dict[str, Any]]:
        server_base = endpoint.base_url[:-3] if endpoint.base_url.endswith("/v1") else endpoint.base_url
        await self._endpoint_json(session, f"{server_base}/health", headers, timeout, endpoint)
        return await self._discover_openai_compatible_endpoint(session, endpoint, headers, timeout)

    @staticmethod
    def _endpoint_model_records(
        endpoint: LocalInferenceEndpoint, models: list[Any]
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for model in models:
            if not isinstance(model, dict):
                continue
            model_id = str(model.get("id") or model.get("model") or model.get("name") or "").strip()
            if not model_id:
                continue
            state = str(model.get("state") or model.get("status") or "").strip().lower()
            # llama.cpp's multimodel router reports state when it knows it. A
            # classic one-model server commonly has no state field; its model
            # list itself is the proof that the model is served.
            if endpoint.availability == "loaded" and state and state not in {"loaded", "ready", "running"}:
                continue
            records.append(
                {
                    "endpoint_id": endpoint.endpoint_id,
                    "adapter": endpoint.adapter,
                    "provider": endpoint.adapter,
                    "model_id": model_id,
                    "id": model_id,
                    "availability": endpoint.availability,
                    "state": state or "served",
                    **{field: model[field] for field in ("remote_model", "remote_host") if model.get(field)},
                }
            )
        records.sort(key=lambda item: item["model_id"])
        return records

    async def _fetch_openrouter_remote(self) -> list[dict[str, Any]]:
        if not self.config.OPENROUTER_API_KEY:
            raise ModelSyncError("OpenRouter API key not configured (OPENROUTER_API_KEY).")

        headers = _remote_json_headers({"Authorization": f"Bearer {self.config.OPENROUTER_API_KEY}"})
        async with aiohttp.ClientSession() as session:
            async with session.get(
                OPENROUTER_MODELS_URL,
                params={"output_modalities": "all"},
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status != 200:
                    raise ModelSyncError(f"OpenRouter API error: {await response.text()}")
                payload = await response.json()

        remote_models: list[dict[str, Any]] = []
        for model in payload.get("data", []) or []:
            model_id = str(model.get("id", "")).strip()
            if not model_id:
                continue

            pricing = model.get("pricing", {}) or {}
            architecture = model.get("architecture", {}) or {}
            output_modalities = architecture.get("output_modalities") or ["text"]
            # Keep the existing text catalog and add decision-only models in
            # the same discovery request. Other output families stay outside it.
            if not {"text", "decisions"}.intersection(output_modalities):
                continue
            decision_only = "decisions" in output_modalities and "text" not in output_modalities
            input_modalities = architecture.get("input_modalities", []) or []
            supported_parameters = _dedupe_strings(model.get("supported_parameters") or [])
            capabilities = _capabilities_from_input_modalities(input_modalities)

            context_length = _context_length_from_remote(model)
            top_provider = model.get("top_provider", {}) or {}
            output_tokens = _output_length_from_remote(
                top_provider,
                fallback=max(context_length // 4, 8192) if context_length else 8192,
            )
            token_provenance = (
                TOKEN_PROVENANCE_PROVIDER_API if context_length > 0 else TOKEN_PROVENANCE_INFERRED
            )

            remote_models.append(
                {
                    "key": model_id,
                    "id": model_id,
                    "model_id": model_id,
                    "name": model.get("name", model_id),
                    "description": model.get("description", ""),
                    "provider": "openrouter",
                    **({"decision_api": {"protocol": "systemone"}} if decision_only else {}),
                    "vendor": model_id.split("/", 1)[0] if "/" in model_id else "openrouter",
                    "context_window": context_length,
                    "input_tokens": context_length,
                    "output_tokens": output_tokens,
                    "token_limits_provenance": token_provenance,
                    "pricing": openrouter_pricing_from_remote(pricing),
                    "capabilities": _dedupe_strings(
                        [cap for cap in capabilities if cap != "text"] + ["decision"]
                        if decision_only else capabilities
                    ),
                    "supported_parameters": supported_parameters,
                    "provider_capabilities": {
                        "audio_input": {"support": "supported" if "audio" in input_modalities else "unsupported", "source": "provider_api"},
                    } if input_modalities else {},
                    "parameter_constraints": _parameter_constraints_for_model(
                        "openrouter",
                        model_id,
                    ),
                    "supported": True,
                    "needs_review": False,
                    "sync_mode": "full",
                    "source": f"https://openrouter.ai/models/{model_id}",
                    "remote_created_at": None,
                    "local_only": False,
                }
            )

        remote_models.sort(key=lambda item: (item.get("vendor", ""), item["name"].lower()))
        return remote_models

    async def _fetch_xai_remote(self) -> list[dict[str, Any]]:
        if not self.config.XAI_API_KEY:
            raise ModelSyncError("xAI API key not configured (XAI_API_KEY).")

        headers = _remote_json_headers({"Authorization": f"Bearer {self.config.XAI_API_KEY}"})
        async with aiohttp.ClientSession() as session:
            async with session.get(
                XAI_LANGUAGE_MODELS_URL,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status != 200:
                    raise ModelSyncError(f"xAI API error: {await response.text()}")
                payload = await response.json()

        current_xai_specs = self._get_provider_specs(self.load_specs(), "xai")
        remote_models: list[dict[str, Any]] = []
        for model in payload.get("models", []) or []:
            model_id = str(model.get("id", "")).strip()
            if not model_id:
                continue

            local_template = self._find_best_local_template("xai", model_id, current_xai_specs)
            remote_context = _context_length_from_remote(model)
            context_length = remote_context or _safe_int(local_template.get("context_window"))
            output_tokens = _output_length_from_remote(model, fallback=_safe_int(local_template.get("output_tokens")))
            if context_length <= 0:
                context_length = _safe_int(local_template.get("context_window"), 128000)
            if output_tokens <= 0:
                output_tokens = _safe_int(local_template.get("output_tokens"), max(context_length // 4, 16384))
            token_provenance = (
                TOKEN_PROVENANCE_PROVIDER_API if remote_context > 0 else TOKEN_PROVENANCE_INFERRED
            )

            input_modalities = model.get("input_modalities", []) or []
            capabilities = _capabilities_from_input_modalities(input_modalities)
            needs_review = not bool(input_modalities)

            remote_models.append(
                {
                    "key": model_id,
                    "id": model_id,
                    "model_id": model_id,
                    "name": _title_case_model_name(model_id),
                    "description": local_template.get("description", f"{_title_case_model_name(model_id)} discovered from xAI language models API."),
                    "provider": "xai",
                    "vendor": "xai",
                    "context_window": context_length,
                    "input_tokens": context_length,
                    "output_tokens": output_tokens,
                    "token_limits_provenance": token_provenance,
                    "pricing": {
                        "input_per_million": _price_per_million_from_cents_per_100m(model.get("prompt_text_token_price")),
                        "output_per_million": _price_per_million_from_cents_per_100m(model.get("completion_text_token_price")),
                    },
                    "capabilities": capabilities,
                    "supported": True,
                    "needs_review": needs_review,
                    "sync_mode": "full",
                    "source": f"https://docs.x.ai/developers/models/{model_id}",
                    "remote_created_at": _iso_from_unix_timestamp(model.get("created")),
                    "aliases": model.get("aliases", []),
                    "local_only": False,
                }
            )

        remote_models.sort(key=lambda item: (item.get("remote_created_at") or "", item["name"].lower()), reverse=True)
        return remote_models

    async def _fetch_openai_remote(self) -> list[dict[str, Any]]:
        if not self.config.OPENAI_API_KEY:
            raise ModelSyncError("OpenAI API key not configured (OPENAI_KEY / OPENAI_API_KEY).")

        headers = _remote_json_headers({"Authorization": f"Bearer {self.config.OPENAI_API_KEY}"})
        async with aiohttp.ClientSession() as session:
            async with session.get(
                OPENAI_MODEL_LIST_URL,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status != 200:
                    raise ModelSyncError(f"OpenAI API error: {await response.text()}")
                payload = await response.json()

            models = [model for model in payload.get("data", []) or []
                      if isinstance(model, dict) and _is_openai_text_candidate(str(model.get("id", "")))]
            # Prefer API metadata if OpenAI starts publishing it. Until then,
            # resolve exact IDs through the provider's official model sheets.
            docs_vision = await fetch_openai_vision_metadata(
                session,
                {model["id"] for model in models if api_image_support(model) is None or api_image_support(model, "audio") is None},
                self.logger,
                include_audio=True,
            )

        current_specs = self._get_provider_specs(self.load_specs(), "openai")
        remote_models: list[dict[str, Any]] = []
        for model in models:
            model_id = str(model.get("id", "")).strip()
            if not model_id or not _is_openai_text_candidate(model_id):
                continue
            entry = self._build_discovery_entry(
                provider="openai",
                model_id=model_id,
                display_name=model_id,
                remote_created_at=_iso_from_unix_timestamp(model.get("created")),
                current_provider_specs=current_specs,
            )
            # OpenAI's model-list API does not publish token limits.
            entry["token_limits_provenance"] = TOKEN_PROVENANCE_INFERRED
            for modality in ("image", "audio"):
                supported = api_image_support(model, modality)
                if supported is not None:
                    _apply_image_support(entry, supported, source="provider_api", source_url=OPENAI_MODEL_LIST_URL, modality=modality)
                elif model_id in docs_vision:
                    declaration, source_url = docs_vision[model_id]
                    _apply_image_support(entry, declaration.get(modality), source="official_docs", source_url=source_url, modality=modality)
            remote_models.append(entry)

        remote_models.sort(key=lambda item: (item.get("remote_created_at") or "", item["model_id"]), reverse=True)
        return remote_models

    async def _fetch_ollama_remote(self) -> list[dict[str, Any]]:
        """Fetch locally installed Ollama models from the native Ollama API."""

        host = getattr(self.config, "OLLAMA_HOST", "")
        version_url = _ollama_api_url(host, "version")
        tags_url = _ollama_api_url(host, "tags")
        show_url = _ollama_api_url(host, "show")
        if not version_url or not tags_url or not show_url:
            raise ModelSyncError("OLLAMA_HOST is not configured.")

        headers = _remote_json_headers()
        timeout = aiohttp.ClientTimeout(total=8)
        async with aiohttp.ClientSession() as session:
            try:
                async with session.get(
                    version_url,
                    headers=headers,
                    timeout=timeout,
                    allow_redirects=False,
                ) as response:
                    if response.status != 200:
                        raise ModelSyncError(
                            f"Ollama API health check failed at {version_url}: {await response.text()}"
                        )
                    version_payload = await response.json()
            except ModelSyncError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                raise ModelSyncError(f"Ollama API is not reachable at {version_url}: {exc}") from exc

            try:
                async with session.get(
                    tags_url,
                    headers=headers,
                    timeout=timeout,
                    allow_redirects=False,
                ) as response:
                    if response.status != 200:
                        raise ModelSyncError(f"Ollama API error at {tags_url}: {await response.text()}")
                    payload = await response.json()
            except ModelSyncError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                raise ModelSyncError(f"Failed to fetch Ollama models from {tags_url}: {exc}") from exc

            models_payload = payload.get("models", []) if isinstance(payload, dict) else []
            if not isinstance(models_payload, list):
                raise ModelSyncError("Ollama API returned an invalid /api/tags payload.")

            # /api/tags does not declare modalities. Read /api/show only during
            # this explicit catalog fetch, once per installed model, without
            # generation or loading a model. Undeclared capabilities are not granted.
            remote_metadata: dict[str, dict[str, Any]] = {}
            for model in models_payload:
                if not isinstance(model, dict):
                    continue
                model_id = str(model.get("model") or model.get("name") or "").strip()
                if not model_id or model_id in remote_metadata:
                    continue
                try:
                    async with session.post(
                        show_url,
                        json={"model": model_id},
                        headers=headers,
                        timeout=timeout,
                        allow_redirects=False,
                    ) as response:
                        if response.status != 200:
                            raise ModelSyncError(
                                f"Ollama metadata error for '{model_id}' at {show_url}: {await response.text()}"
                            )
                        show_payload = await response.json()
                except ModelSyncError:
                    raise
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
                    raise ModelSyncError(
                        f"Failed to fetch Ollama metadata for '{model_id}' at {show_url}: {exc}"
                    ) from exc

                if not isinstance(show_payload, dict):
                    raise ModelSyncError(f"Ollama metadata for '{model_id}' is not an object.")
                declared_capabilities = show_payload.get("capabilities")
                if declared_capabilities is None:
                    declared_capabilities = []
                if not isinstance(declared_capabilities, list):
                    raise ModelSyncError(f"Ollama capabilities for '{model_id}' are not a list.")
                remote_metadata[model_id] = {
                    **show_payload,
                    "capabilities": _dedupe_strings(declared_capabilities),
                }

        current_specs = self._get_provider_specs(self.load_specs(), "ollama")
        remote_models: list[dict[str, Any]] = []
        for model in models_payload:
            if not isinstance(model, dict):
                continue
            model_id = str(model.get("model") or model.get("name") or "").strip()
            if not model_id:
                continue

            # Local limits and controls belong to this exact installed model.
            # A shared name prefix is not evidence of identity or capabilities.
            local_template = current_specs.get(model_id, {})
            metadata = remote_metadata[model_id]
            details = metadata.get("details") or model.get("details") or {}
            context_window = _safe_int(
                local_template.get("context_window"), OLLAMA_DEFAULT_CONTEXT_WINDOW,
            )
            output_tokens = _safe_int(
                local_template.get("output_tokens"),
                OLLAMA_DEFAULT_OUTPUT_TOKENS,
            )
            input_tokens = _safe_int(local_template.get("input_tokens"), context_window)
            if input_tokens <= 0:
                input_tokens = context_window
            if context_window <= 0:
                context_window = input_tokens or OLLAMA_DEFAULT_CONTEXT_WINDOW
            if output_tokens <= 0:
                output_tokens = OLLAMA_DEFAULT_OUTPUT_TOKENS

            # num_ctx is a configured runtime limit; architectural context_length
            # in model_info is not evidence that the local server can use it.
            configured_context = re.search(
                r"(?m)^\s*num_ctx\s+(\d+)\s*$", str(metadata.get("parameters") or "")
            )
            if configured_context and int(configured_context.group(1)) > 0:
                context_window = min(context_window, int(configured_context.group(1)))
                input_tokens = min(input_tokens, context_window)
                output_tokens = min(output_tokens, context_window)

            display_name = str(model.get("name") or model_id).strip()
            description = _ollama_description(model_id, details)
            capabilities = [
                mapped
                for native, mapped in OLLAMA_CAPABILITY_MAP.items()
                if native in metadata["capabilities"]
            ]

            remote_models.append(
                {
                    "key": model_id,
                    "id": model_id,
                    "model_id": model_id,
                    "name": display_name,
                    "description": description,
                    "provider": "ollama",
                    **{field: metadata.get(field) or model.get(field)
                       for field in ("remote_model", "remote_host") if metadata.get(field) or model.get(field)},
                    **({"decision_api": {"protocol": "systemone"}}
                       if "decision" in capabilities else {}),
                    "vendor": "ollama",
                    "context_window": context_window,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "token_limits_provenance": TOKEN_PROVENANCE_LOCAL_CONFIG,
                    "pricing": {
                        "input_per_million": 0.0,
                        "output_per_million": 0.0,
                    },
                    "capabilities": _dedupe_strings(capabilities),
                    "provider_capabilities": {
                        "text": {
                            "support": "supported" if "text" in capabilities else "unsupported",
                            "source": "provider_api",
                            "source_url": show_url,
                            "verified_at": _utc_now_iso(),
                        },
                    },
                    "supported_parameters": _dedupe_strings(local_template.get("supported_parameters") or []),
                    "supported": True,
                    "needs_review": False,
                    "sync_mode": "full",
                    "source": OLLAMA_MODEL_LIST_SOURCE,
                    "remote_created_at": model.get("modified_at"),
                    "local_only": False,
                    "raw": {
                        "digest": model.get("digest"),
                        "size": model.get("size"),
                        "details": details,
                        "capabilities": metadata["capabilities"],
                        "ollama_version": version_payload.get("version") if isinstance(version_payload, dict) else None,
                    },
                }
            )

        remote_models.sort(key=lambda item: item["name"].lower())
        return remote_models

    async def _fetch_llamacpp_remote(self) -> list[dict[str, Any]]:
        """Discover models from one configured llama.cpp server without generation."""

        urls = _llamacpp_urls(getattr(self.config, "LLAMACPP_BASE_URL", ""))
        if not urls:
            raise ModelSyncError("LLAMACPP_BASE_URL is not configured.")

        endpoint_alias = str(
            getattr(self.config, "LLAMACPP_ENDPOINT_ALIAS", "llamacpp") or "llamacpp"
        ).strip()
        if not endpoint_alias:
            endpoint_alias = "llamacpp"

        api_key = getattr(self.config, "LLAMACPP_API_KEY", "")
        headers = _remote_json_headers(
            {"Authorization": f"Bearer {api_key}"} if api_key else None
        )
        timeout = aiohttp.ClientTimeout(total=8)
        payloads: dict[str, Any] = {}
        async with aiohttp.ClientSession() as session:
            for name, url in urls.items():
                try:
                    async with session.get(
                        url,
                        headers=headers,
                        timeout=timeout,
                        allow_redirects=False,
                    ) as response:
                        if response.status != 200:
                            raise ModelSyncError(
                                f"llama.cpp discovery failed at {url}: {await response.text()}"
                            )
                        payloads[name] = await response.json()
                except ModelSyncError:
                    raise
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
                    raise ModelSyncError(
                        f"llama.cpp endpoint is not reachable at {url}: {exc}"
                    ) from exc

        props = payloads.get("props") if isinstance(payloads.get("props"), dict) else {}
        runtime_context = _safe_int(props.get("n_ctx"))
        if runtime_context <= 0:
            default_settings = props.get("default_generation_settings")
            if isinstance(default_settings, dict):
                runtime_context = _safe_int(default_settings.get("n_ctx"))
        if runtime_context <= 0:
            raise ModelSyncError("llama.cpp /props did not provide a positive effective n_ctx.")

        default_settings = props.get("default_generation_settings")
        runtime_n_predict = _safe_int(
            default_settings.get("n_predict") if isinstance(default_settings, dict) else None
        )

        models_payload = payloads.get("models") if isinstance(payloads.get("models"), dict) else {}
        models_data = models_payload.get("data", []) if isinstance(models_payload, dict) else []
        if not isinstance(models_data, list):
            raise ModelSyncError("llama.cpp /v1/models returned an invalid data payload.")

        slots_payload = payloads.get("slots")
        slot_count = len(slots_payload) if isinstance(slots_payload, list) else None
        slot_context_limits: list[int] = []
        busy_slot_count = 0
        if isinstance(slots_payload, list):
            for slot in slots_payload:
                if not isinstance(slot, dict):
                    continue
                if slot.get("is_processing") is True:
                    busy_slot_count += 1
                # llama.cpp exposes these exact context keys per slot across
                # supported server response shapes. A loaded slot can have a
                # smaller usable context than /props, so discovery must publish
                # the conservative shared ceiling rather than over-admit calls.
                for key in ("n_ctx", "context"):
                    slot_context = _safe_int(slot.get(key))
                    if slot_context > 0:
                        slot_context_limits.append(slot_context)

        if slot_context_limits:
            runtime_context = min(runtime_context, min(slot_context_limits))
        chat_template_caps = props.get("chat_template_caps")
        supports_reasoning_effort = (
            isinstance(chat_template_caps, dict)
            and chat_template_caps.get("supports_reasoning_effort") is True
        )
        capabilities = ["text"]
        modalities = props.get("modalities")
        if isinstance(modalities, dict) and modalities.get("vision") is True:
            capabilities.append("vision")
        supported_parameters: list[str] = []
        if supports_reasoning_effort:
            capabilities.append("reasoning")
            supported_parameters.append("reasoning_effort")
        current_specs = self._get_provider_specs(self.load_specs(), "llamacpp")
        remote_models: list[dict[str, Any]] = []
        for model in models_data:
            if not isinstance(model, dict):
                continue
            model_id = str(model.get("id") or "").strip()
            if not model_id:
                continue
            local_template = self._find_best_local_template("llamacpp", model_id, current_specs)
            configured_output_cap = _safe_int(
                getattr(self.config, "LLAMACPP_MAX_OUTPUT_TOKENS", 4096), 4096
            )
            if configured_output_cap <= 0:
                configured_output_cap = 4096
            output_tokens = min(configured_output_cap, runtime_context)
            if runtime_n_predict > 0:
                output_tokens = min(output_tokens, runtime_n_predict)
            remote_models.append(
                {
                    "key": model_id,
                    "id": model_id,
                    "model_id": model_id,
                    "name": str(local_template.get("name") or model_id),
                    "description": str(
                        local_template.get("description")
                        or f"{model_id} served locally through llama.cpp."
                    ),
                    "provider": "llamacpp",
                    "vendor": "llama.cpp",
                    "context_window": runtime_context,
                    "input_tokens": runtime_context,
                    "output_tokens": output_tokens,
                    "token_limits_provenance": TOKEN_PROVENANCE_LOCAL_CONFIG,
                    "pricing": {"input_per_million": 0.0, "output_per_million": 0.0},
                    "capabilities": capabilities,
                    "supported_parameters": supported_parameters,
                    "supported": True,
                    "needs_review": False,
                    "sync_mode": "discovery-assisted",
                    "source": LLAMACPP_MODEL_LIST_SOURCE,
                    "remote_created_at": None,
                    "local_only": False,
                    "sync_metadata": {
                        "endpoint_alias": endpoint_alias,
                        "effective_context_window": runtime_context,
                        "slot_count": slot_count,
                        "slot_context_limits": slot_context_limits,
                        "busy_slot_count": busy_slot_count,
                        "health_checked": True,
                    },
                    "raw": {
                        "server_props": props,
                        "slot_summary": {
                            "slot_count": slot_count,
                            "context_limits": slot_context_limits,
                            "busy_slot_count": busy_slot_count,
                        },
                        "model": model,
                    },
                }
            )

        remote_models.sort(key=lambda item: item["name"].lower())
        return remote_models

    async def _fetch_anthropic_remote(self) -> list[dict[str, Any]]:
        if not self.config.ANTHROPIC_API_KEY:
            raise ModelSyncError("Anthropic API key not configured (ANTHROPIC_API_KEY).")

        headers = _remote_json_headers(
            {
                "x-api-key": self.config.ANTHROPIC_API_KEY,
                "anthropic-version": ANTHROPIC_API_VERSION,
            }
        )
        all_models: list[dict[str, Any]] = []
        seen_cursors: set[str] = set()
        params = {"limit": 1000}
        async with aiohttp.ClientSession() as session:
            while True:
                async with session.get(
                    ANTHROPIC_MODEL_LIST_URL,
                    headers=headers,
                    params=params,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as response:
                    if response.status != 200:
                        raise ModelSyncError(f"Anthropic API error: {await response.text()}")
                    payload = await response.json()
                all_models.extend(payload.get("data", []) or [])
                if not payload.get("has_more"):
                    break
                cursor = payload.get("last_id")
                if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                    raise ModelSyncError("Anthropic returned an invalid model-list pagination cursor.")
                seen_cursors.add(cursor)
                params = {"limit": 1000, "after_id": cursor}

        current_specs = self._get_provider_specs(self.load_specs(), "anthropic")
        remote_models: list[dict[str, Any]] = []
        for model in all_models:
            model_id = str(model.get("id", "")).strip()
            if not model_id or not model_id.startswith("claude-"):
                continue
            entry = self._build_discovery_entry(
                provider="anthropic",
                model_id=model_id,
                display_name=model.get("display_name", model_id),
                remote_created_at=model.get("created_at"),
                current_provider_specs=current_specs,
            )
            # Prefer an explicit provider declaration over stale local metadata.
            # Missing/unknown metadata must not erase a manually verified value.
            _apply_image_support(
                entry, api_image_support(model), source="provider_api", source_url=ANTHROPIC_MODEL_LIST_URL,
            )

            # The Anthropic Models API now returns per-model context/output limits.
            api_max_input = _safe_int(model.get("max_input_tokens"))
            api_max_output = _safe_int(_nested_lookup(model, "max_tokens", "max_output_tokens"))
            if api_max_input > 0:
                entry["context_window"] = api_max_input
                entry["input_tokens"] = api_max_input
                entry["token_limits_provenance"] = TOKEN_PROVENANCE_PROVIDER_API
            else:
                entry["token_limits_provenance"] = TOKEN_PROVENANCE_INFERRED
            if api_max_output > 0:
                entry["output_tokens"] = api_max_output
            remote_models.append(entry)

        remote_models.sort(key=lambda item: (item.get("remote_created_at") or "", item["model_id"]), reverse=True)
        return remote_models

    async def _fetch_google_remote(self) -> list[dict[str, Any]]:
        """Fetch available models from Google Generative Language API."""
        api_key = self.config.GOOGLE_API_KEY
        if not api_key:
            raise ModelSyncError("GOOGLE_API_KEY / GEMINI_KEY not configured.")

        current_specs = self._get_provider_specs(self.load_specs(), "google")
        headers = _remote_json_headers({"x-goog-api-key": api_key})
        all_models: list[dict[str, Any]] = []

        async with aiohttp.ClientSession() as session:
            page_token = None
            while True:
                params = {"pageSize": "100"}
                if page_token:
                    params["pageToken"] = page_token
                async with session.get(GOOGLE_MODELS_URL, headers=headers, params=params) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        raise ModelSyncError(f"Google API returned {resp.status}: {text[:300]}")
                    data = await resp.json()

                for model in data.get("models", []):
                    if not _is_google_text_candidate(model):
                        continue

                    # Strip "models/" prefix from name
                    raw_name = model.get("name", "")
                    model_id = raw_name.replace("models/", "", 1) if raw_name.startswith("models/") else raw_name
                    if not model_id:
                        continue

                    display_name = model.get("displayName", _title_case_model_name(model_id))
                    description = model.get("description", "")
                    input_tokens = _safe_int(model.get("inputTokenLimit"))
                    output_tokens = _safe_int(model.get("outputTokenLimit"))

                    entry = self._build_discovery_entry(
                        provider="google",
                        model_id=model_id,
                        display_name=display_name,
                        remote_created_at=None,  # Google API doesn't return creation date
                        current_provider_specs=current_specs,
                        remote_description=description,
                    )
                    # Override with actual API values
                    entry["input_tokens"] = input_tokens
                    entry["output_tokens"] = output_tokens
                    entry["context_window"] = input_tokens
                    entry["source"] = GOOGLE_MODELS_URL
                    if "createDecision" in model.get("supportedGenerationMethods", []):
                        entry["decision_api"] = {"protocol": "google_decisions"}
                        entry["output_tokens"] = 0
                        entry["capabilities"] = _dedupe_strings(
                            [cap for cap in entry.get("capabilities", []) if cap != "text"] + ["decision"]
                        )
                    entry["token_limits_provenance"] = (
                        TOKEN_PROVENANCE_PROVIDER_API
                        if (input_tokens > 0 or output_tokens > 0)
                        else TOKEN_PROVENANCE_INFERRED
                    )

                    all_models.append(entry)

                page_token = data.get("nextPageToken")
                if not page_token:
                    break

            # The Models API publishes no modalities; resolve exact model codes
            # through the provider's official per-model documentation tables.
            docs_vision = await fetch_gemini_vision_metadata(
                session, {entry["model_id"] for entry in all_models}, self.logger,
                include_audio=True,
            )

        for entry in all_models:
            if entry["model_id"] in docs_vision:
                declaration, source_url = docs_vision[entry["model_id"]]
                for modality in ("image", "audio"):
                    _apply_image_support(entry, declaration.get(modality), source="official_docs", source_url=source_url, modality=modality)

        self.logger.info("Fetched %d generation and decision models from Google API", len(all_models))
        return all_models

    async def _fetch_minimax_remote(self) -> list[dict[str, Any]]:
        """Fetch MiniMax OpenAI-compatible model discoveries."""

        api_key = getattr(self.config, "MINIMAX_API_KEY", "")
        if not api_key:
            raise ModelSyncError("MINIMAX_API_KEY not configured.")

        headers = _remote_json_headers({"Authorization": f"Bearer {api_key}"})
        async with aiohttp.ClientSession() as session:
            async with session.get(
                MINIMAX_MODELS_URL,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status != 200:
                    raise ModelSyncError(f"MiniMax API error: {await response.text()}")
                payload = await response.json()

        current_specs = self._get_provider_specs(self.load_specs(), "minimax")
        remote_models: list[dict[str, Any]] = []
        for model in payload.get("data", []) or []:
            model_id = str(model.get("id", "")).strip()
            if not model_id:
                continue
            entry = self._build_discovery_entry(
                provider="minimax",
                model_id=model_id,
                display_name=model_id,
                remote_created_at=_iso_from_unix_timestamp(model.get("created")),
                current_provider_specs=current_specs,
            )
            # MiniMax's model-list API does not publish token limits.
            entry["token_limits_provenance"] = TOKEN_PROVENANCE_INFERRED
            remote_models.append(entry)

        remote_models.sort(key=lambda item: (item.get("remote_created_at") or "", item["model_id"]), reverse=True)
        return remote_models

    async def _fetch_moonshot_remote(self) -> list[dict[str, Any]]:
        """Fetch Moonshot/Kimi OpenAI-compatible model discoveries."""

        api_key = getattr(self.config, "MOONSHOT_API_KEY", "")
        if not api_key:
            raise ModelSyncError("MOONSHOT_API_KEY / KIMI_API_KEY not configured.")

        headers = _remote_json_headers({"Authorization": f"Bearer {api_key}"})
        async with aiohttp.ClientSession() as session:
            async with session.get(
                MOONSHOT_MODELS_URL,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status != 200:
                    raise ModelSyncError(f"Moonshot API error: {await response.text()}")
                payload = await response.json()

        current_specs = self._get_provider_specs(self.load_specs(), "moonshot")
        remote_models: list[dict[str, Any]] = []
        for model in payload.get("data", []) or []:
            model_id = str(model.get("id", "")).strip()
            if not model_id:
                continue

            entry = self._build_discovery_entry(
                provider="moonshot",
                model_id=model_id,
                display_name=model_id,
                remote_created_at=_iso_from_unix_timestamp(model.get("created")),
                current_provider_specs=current_specs,
            )

            remote_context = _safe_int(model.get("context_length"))
            context_length = remote_context or _safe_int(entry.get("context_window"))
            if context_length > 0:
                entry["context_window"] = context_length
                entry["input_tokens"] = context_length
                if not current_specs.get(model_id):
                    entry["output_tokens"] = max(context_length // 4, 8192)
            entry["token_limits_provenance"] = (
                TOKEN_PROVENANCE_PROVIDER_API if remote_context > 0 else TOKEN_PROVENANCE_INFERRED
            )

            capabilities = ["text"]
            if model.get("supports_image_in") is True:
                capabilities.append("vision")
            if model.get("supports_video_in") is True:
                capabilities.append("video")
            if model.get("supports_reasoning") is True:
                capabilities.append("reasoning")
            entry["capabilities"] = _dedupe_strings(capabilities)
            if is_kimi_fixed_sampling_model("moonshot", model_id):
                entry["supported_parameters"] = _dedupe_strings(
                    entry.get("supported_parameters")
                    or [
                        "max_completion_tokens",
                        "response_format",
                        "stream",
                        "stream_options",
                        "thinking",
                        "tool_choice",
                        "tools",
                    ]
                )
            entry["parameter_constraints"] = _parameter_constraints_for_model(
                "moonshot",
                model_id,
            )
            entry["raw"] = {
                "supports_image_in": model.get("supports_image_in"),
                "supports_video_in": model.get("supports_video_in"),
                "supports_reasoning": model.get("supports_reasoning"),
                "owned_by": model.get("owned_by"),
            }
            remote_models.append(entry)

        remote_models.sort(key=lambda item: (item.get("remote_created_at") or "", item["model_id"]), reverse=True)
        return remote_models

    def _build_discovery_entry(
        self,
        *,
        provider: str,
        model_id: str,
        display_name: str,
        remote_created_at: str | None,
        current_provider_specs: dict[str, dict[str, Any]],
        remote_description: str = "",
    ) -> dict[str, Any]:
        existing = current_provider_specs.get(model_id)
        template = existing or self._find_best_local_template(provider, model_id, current_provider_specs)
        existing_sync_meta = dict(existing.get("sync_metadata", {}) or {}) if existing else {}
        capabilities = list(existing.get("capabilities", [])) if existing else ["text"]
        suggested = not bool(existing)
        needs_review = bool(existing_sync_meta.get("needs_review")) if existing else True

        context_window = _safe_int(template.get("context_window"), 0) if template else 0
        output_tokens = _safe_int(template.get("output_tokens"), 0) if template else 0
        input_tokens = _safe_int(template.get("input_tokens"), context_window) if template else context_window

        if provider == "openai" and context_window <= 0:
            context_window = 128000
        elif provider == "anthropic" and context_window <= 0:
            context_window = 200000
        if input_tokens <= 0:
            input_tokens = context_window
        if output_tokens <= 0:
            output_tokens = max(context_window // 4, 8192) if context_window else 8192
        description = remote_description or (existing.get("description", "") if existing else "")
        if not description and not existing:
            description = f"{display_name} auto-discovered from the {provider.title()} models API."
        if needs_review:
            description = _review_description(description)

        # A similar ID is not a tariff. Keep unknown rates absent, including
        # on the next sync, and retain prices curated for this exact model.
        pricing = existing.get("pricing") if existing else None

        source_urls = {
            "openai": "https://developers.openai.com/api/reference/resources/models/methods/list",
            "anthropic": "https://docs.anthropic.com/en/api/models-list",
            "google": GOOGLE_MODELS_URL,
            "minimax": MINIMAX_MODELS_URL,
            "moonshot": MOONSHOT_MODELS_URL,
        }
        source_url = source_urls.get(provider, "")

        return {
            "key": model_id,
            "id": model_id,
            "model_id": model_id,
            "name": existing.get("name", _title_case_model_name(display_name)) if existing else _title_case_model_name(display_name),
            "description": description,
            "provider": provider,
            "vendor": provider,
            "context_window": context_window,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "pricing": _normalize_pricing_block(pricing),
            "capabilities": _dedupe_strings(capabilities or ["text"]),
            "provider_capabilities": dict(existing.get("provider_capabilities") or {}) if existing else {},
            "supported": bool(template) or provider in DISCOVERY_SYNC_PROVIDERS,
            "needs_review": needs_review,
            "sync_mode": "discovery-assisted",
            "source": source_url,
            "remote_created_at": remote_created_at,
            "local_only": False,
            "suggested_from": template.get("model_id", template.get("name")) if template else None,
            "suggested": suggested,
        }

    def _find_best_local_template(
        self,
        provider: str,
        model_id: str,
        current_provider_specs: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        normalized_target = _normalize_model_hint(provider, model_id)
        best_score = -1
        best_template: dict[str, Any] | None = None

        for key, spec in current_provider_specs.items():
            candidates = [key]
            model_identifier = spec.get("model_id")
            if model_identifier:
                candidates.append(str(model_identifier))

            for candidate in candidates:
                normalized_candidate = _normalize_model_hint(provider, candidate)
                if normalized_candidate == normalized_target:
                    return spec
                common_prefix = os.path.commonprefix([normalized_candidate, normalized_target])
                score = len(common_prefix)
                if score > best_score and score >= 4:
                    best_score = score
                    best_template = spec

        return dict(best_template or {})

    def _merge_remote_with_local(self, provider: str, remote_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        specs = self.load_specs()
        current_provider_specs = self._get_provider_specs(specs, provider)
        merged: list[dict[str, Any]] = []
        remote_keys: set[str] = set()

        for model in remote_models:
            key = model["key"]
            remote_keys.add(key)
            local_spec = current_provider_specs.get(key)
            entry = dict(model)
            entry["exists_locally"] = local_spec is not None
            entry["status"] = self._determine_remote_status(provider, entry, local_spec)
            merged.append(entry)

        if provider in FULL_SYNC_PROVIDERS:
            for key, local_spec in current_provider_specs.items():
                if key in remote_keys:
                    continue
                merged.append(
                    {
                        "key": key,
                        "id": local_spec.get("model_id", key),
                        "model_id": local_spec.get("model_id", key),
                        "name": local_spec.get("name", key),
                        "description": local_spec.get("description", ""),
                        "provider": provider,
                        "vendor": provider,
                        "context_window": local_spec.get("context_window", local_spec.get("input_tokens", 0)),
                        "input_tokens": local_spec.get("input_tokens", local_spec.get("context_window", 0)),
                        "output_tokens": local_spec.get("output_tokens", 0),
                        "pricing": local_spec.get("pricing", {}),
                        "capabilities": local_spec.get("capabilities", []),
                        "supported_parameters": local_spec.get("supported_parameters", []),
                        "parameter_constraints": local_spec.get("parameter_constraints", {}),
                        "supported": True,
                        "needs_review": False,
                        "sync_mode": self.get_sync_mode(provider),
                        "source": local_spec.get("source"),
                        "remote_created_at": (local_spec.get("sync_metadata", {}) or {}).get("remote_created_at"),
                        "local_only": True,
                        "exists_locally": True,
                        "status": "stale",
                    }
                )

        sort_key = (
            (lambda item: (item.get("vendor", ""), item["name"].lower()))
            if provider == "openrouter"
            else (lambda item: ((item.get("remote_created_at") or ""), item["name"].lower()))
        )
        merged.sort(key=sort_key, reverse=provider in {"openai", "anthropic", "xai", "minimax", "moonshot"})
        return merged

    def _determine_remote_status(
        self,
        provider: str,
        remote_model: dict[str, Any],
        local_spec: dict[str, Any] | None,
    ) -> str:
        if local_spec is None:
            return "review" if provider in DISCOVERY_SYNC_PROVIDERS and provider != "llamacpp" else "new"
        if provider in DISCOVERY_SYNC_PROVIDERS and provider != "llamacpp":
            sync_meta = local_spec.get("sync_metadata", {}) or {}
            return "review" if sync_meta.get("needs_review") else "enabled"

        generated_spec = self._build_provider_spec(provider, remote_model, local_spec)
        relevant_fields = (
            "model_id",
            "name",
            "description",
            "input_tokens",
            "output_tokens",
            "context_window",
            "pricing",
            "capabilities",
            "supported_parameters",
            "parameter_constraints",
            "source",
        )
        has_changes = any(local_spec.get(field) != generated_spec.get(field) for field in relevant_fields)
        return "update" if has_changes else "enabled"

    def _summarize_remote_models(self, models: list[dict[str, Any]]) -> dict[str, int]:
        summary = {
            "total": len(models),
            "enabled": 0,
            "new": 0,
            "update": 0,
            "review": 0,
            "stale": 0,
        }
        for model in models:
            status = model.get("status")
            if status in summary:
                summary[status] += 1
        return summary

    def sync_provider(self, provider: str, selected_models: list[dict[str, Any]]) -> dict[str, Any]:
        provider = provider.strip().lower()
        if provider not in SUPPORTED_SYNC_PROVIDERS:
            raise ModelSyncError(f"Unsupported provider '{provider}'.")
        if not isinstance(selected_models, list):
            raise ModelSyncError("Invalid sync payload: 'models' must be a list.")

        with _SPECS_WRITE_LOCK:
            specs = self.load_specs()
            current_provider_specs = self._get_provider_specs(specs, provider)
            current_keys = set(current_provider_specs.keys())
            new_provider_specs: dict[str, dict[str, Any]]

            if provider in FULL_SYNC_PROVIDERS:
                new_provider_specs = {}
                for model in selected_models:
                    key = str(
                        _nested_lookup(model, "key", "model_id", "id", "model")
                        or ""
                    ).strip()
                    if not key:
                        continue
                    current_spec = current_provider_specs.get(key)
                    if bool(_nested_lookup(model, "local_only")) and current_spec:
                        new_provider_specs[key] = dict(current_spec)
                        continue
                    new_provider_specs[key] = self._build_provider_spec(provider, model, current_spec)
            else:
                new_provider_specs = dict(current_provider_specs)
                for model in selected_models:
                    key = str(
                        _nested_lookup(model, "key", "model_id", "id", "model")
                        or ""
                    ).strip()
                    if not key:
                        continue
                    current_spec = new_provider_specs.get(key)
                    new_provider_specs[key] = self._build_provider_spec(provider, model, current_spec)

            if "model_specifications" not in specs:
                specs["model_specifications"] = {}
            specs["model_specifications"][provider] = new_provider_specs
            self._enforce_token_invariants(provider, new_provider_specs)
            self._validate_model_references(specs)

            added_keys = set(new_provider_specs.keys()) - current_keys
            removed_keys = current_keys - set(new_provider_specs.keys())
            updated = 0
            for key in set(new_provider_specs.keys()) & current_keys:
                if current_provider_specs.get(key) != new_provider_specs.get(key):
                    updated += 1

            backup_path = self._create_backup()
            self._write_specs_atomic(specs)
            self.config.reload_model_specifications()

        self.logger.info(
            "Model sync complete for provider=%s added=%d updated=%d removed=%d backup=%s",
            provider,
            len(added_keys),
            updated,
            len(removed_keys),
            backup_path,
        )

        return {
            "success": True,
            "provider": provider,
            "sync_mode": self.get_sync_mode(provider),
            "added": len(added_keys),
            "updated": updated,
            "removed": len(removed_keys),
            "backup_path": str(backup_path),
            "reloaded": True,
            "message": (
                f"{provider} sync complete. "
                f"Added {len(added_keys)}, updated {updated}, removed {len(removed_keys)}."
            ),
        }

    def delete_model(self, provider: str, model_id: str) -> dict[str, Any]:
        """Remove a single model from the catalog."""
        model_id = model_id.strip()
        if not model_id or len(model_id) > 256:
            raise ModelSyncError("Invalid model_id.")
        provider = provider.strip().lower()
        if provider not in SUPPORTED_SYNC_PROVIDERS:
            raise ModelSyncError(f"Unsupported provider '{provider}'.")

        with _SPECS_WRITE_LOCK:
            specs = self.load_specs()
            provider_specs = self._get_provider_specs(specs, provider)
            if model_id not in provider_specs:
                raise ModelSyncError(f"Model '{model_id}' not found in {provider}.")

            del provider_specs[model_id]
            specs["model_specifications"][provider] = provider_specs
            self._validate_model_references(specs)

            backup_path = self._create_backup()
            self._write_specs_atomic(specs)
            self.config.reload_model_specifications()

        self.logger.info("Deleted model %s from provider %s, backup=%s", model_id, provider, backup_path)
        return {"success": True, "deleted": model_id, "provider": provider}

    def toggle_model(self, provider: str, model_id: str, enabled: bool) -> dict[str, Any]:
        """Enable or disable a model in the catalog."""
        model_id = model_id.strip()
        if not model_id or len(model_id) > 256:
            raise ModelSyncError("Invalid model_id.")
        provider = provider.strip().lower()
        if provider not in SUPPORTED_SYNC_PROVIDERS:
            raise ModelSyncError(f"Unsupported provider '{provider}'.")

        with _SPECS_WRITE_LOCK:
            specs = self.load_specs()
            provider_specs = self._get_provider_specs(specs, provider)
            if model_id not in provider_specs:
                raise ModelSyncError(f"Model '{model_id}' not found in {provider}.")

            if not enabled:
                # Prevent disabling models referenced by defaults or aliases.
                # Temporarily remove and validate (same pattern as delete_model).
                test_specs = json.loads(json.dumps(specs))
                del test_specs["model_specifications"][provider][model_id]
                self._validate_model_references(test_specs)

            provider_specs[model_id]["enabled"] = enabled
            self._create_backup()
            self._write_specs_atomic(specs)
            self.config.reload_model_specifications()

        self.logger.info("Toggled model %s in %s: enabled=%s", model_id, provider, enabled)
        return {"success": True, "model_id": model_id, "provider": provider, "enabled": enabled}

    def sync_providers_bulk(self, providers: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        """Sync multiple providers in a single atomic operation."""
        with _SPECS_WRITE_LOCK:
            specs = self.load_specs()
            per_provider_stats: dict[str, dict[str, Any]] = {}

            for provider, selected_models in providers.items():
                provider = provider.strip().lower()
                if provider not in SUPPORTED_SYNC_PROVIDERS:
                    raise ModelSyncError(f"Unsupported provider '{provider}'.")
                if not isinstance(selected_models, list):
                    raise ModelSyncError(f"Invalid payload for '{provider}': must be a list.")

                current_provider_specs = self._get_provider_specs(specs, provider)
                current_keys = set(current_provider_specs.keys())
                new_provider_specs: dict[str, dict[str, Any]]

                if provider in FULL_SYNC_PROVIDERS:
                    new_provider_specs = {}
                    for model in selected_models:
                        key = str(
                            _nested_lookup(model, "key", "model_id", "id", "model") or ""
                        ).strip()
                        if not key:
                            continue
                        current_spec = current_provider_specs.get(key)
                        if bool(_nested_lookup(model, "local_only")) and current_spec:
                            new_provider_specs[key] = dict(current_spec)
                            continue
                        new_provider_specs[key] = self._build_provider_spec(provider, model, current_spec)
                else:
                    new_provider_specs = dict(current_provider_specs)
                    for model in selected_models:
                        key = str(
                            _nested_lookup(model, "key", "model_id", "id", "model") or ""
                        ).strip()
                        if not key:
                            continue
                        current_spec = new_provider_specs.get(key)
                        new_provider_specs[key] = self._build_provider_spec(provider, model, current_spec)

                if "model_specifications" not in specs:
                    specs["model_specifications"] = {}
                specs["model_specifications"][provider] = new_provider_specs
                self._enforce_token_invariants(provider, new_provider_specs)

                added_keys = set(new_provider_specs.keys()) - current_keys
                removed_keys = current_keys - set(new_provider_specs.keys())
                updated = sum(
                    1 for key in set(new_provider_specs.keys()) & current_keys
                    if current_provider_specs.get(key) != new_provider_specs.get(key)
                )
                per_provider_stats[provider] = {
                    "added": len(added_keys),
                    "updated": updated,
                    "removed": len(removed_keys),
                }

            self._validate_model_references(specs)
            backup_path = self._create_backup()
            self._write_specs_atomic(specs)
            self.config.reload_model_specifications()

        self.logger.info(
            "Bulk sync complete: %s, backup=%s",
            ", ".join(f"{p}: +{s['added']}~{s['updated']}-{s['removed']}" for p, s in per_provider_stats.items()),
            backup_path,
        )

        return {
            "success": True,
            "providers": per_provider_stats,
            "backup_path": str(backup_path),
            "message": "Bulk sync complete.",
        }

    def _build_provider_spec(
        self,
        provider: str,
        model: dict[str, Any],
        current_spec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        current_spec = dict(current_spec or {})
        decision_api = _nested_lookup(model, "decision_api")
        if decision_api is not None and (
            not isinstance(decision_api, dict) or set(decision_api) != {"protocol"}
            or decision_api.get("protocol") not in ("systemone", "openai_decisions", "google_decisions")
        ):
            raise ModelSyncError("Decision discovery accepts only a protocol; destinations and credentials are administrative settings.")
        key = str(_nested_lookup(model, "key", "model_id", "id", "model") or "").strip()
        model_id = str(_nested_lookup(model, "model_id", "id", "key", "model") or key).strip()
        name = str(model.get("name") or current_spec.get("name") or _title_case_model_name(model_id))
        description = str(model.get("description") or current_spec.get("description") or "")
        context_window = _safe_int(model.get("context_window"), _safe_int(current_spec.get("context_window")))
        input_tokens = _safe_int(model.get("input_tokens"), _safe_int(current_spec.get("input_tokens"), context_window))
        output_tokens = _safe_int(model.get("output_tokens"), _safe_int(current_spec.get("output_tokens")))
        if input_tokens <= 0:
            input_tokens = context_window
        if context_window <= 0:
            context_window = input_tokens
        if output_tokens <= 0:
            output_tokens = max(context_window // 4, 8192) if context_window else 8192
        if decision_api is not None or "decision_api" in current_spec:
            output_tokens = 0

        pricing = dict(model.get("pricing") or {})
        raw_pricing = (model.get("raw") or {}).get("pricing") or {}
        if "per_request" not in pricing and "per_request" in raw_pricing:
            pricing["per_request"] = raw_pricing["per_request"]
        current_pricing = current_spec.get("pricing") or {}
        if "audio_input_per_million" not in pricing and "audio_input_per_million" in current_pricing:
            pricing["audio_input_per_million"] = current_pricing["audio_input_per_million"]
        capabilities = model.get("capabilities")
        if capabilities is None or (not capabilities and provider != "ollama"):
            capabilities = current_spec.get("capabilities") or ["text"]
        supported_parameters = model.get("supported_parameters")
        if supported_parameters is None:
            supported_parameters = current_spec.get("supported_parameters")
        parameter_constraints = model.get("parameter_constraints")
        if parameter_constraints is None:
            parameter_constraints = current_spec.get("parameter_constraints")
        sync_mode = self.get_sync_mode(provider)
        # dict(current_spec.get(...)) preserves prior sync_metadata keys such as
        # context_suspect; the update below never overwrites them.
        sync_meta = dict(current_spec.get("sync_metadata", {}) or {})
        token_provenance = _nested_lookup(model, "token_limits_provenance") or _default_token_provenance(provider)
        sync_meta.update(
            {
                "managed_by_ui": True,
                "provider_sync": provider,
                "sync_mode": sync_mode,
                "last_synced_at": _utc_now_iso(),
                "remote_created_at": _nested_lookup(model, "remote_created_at", "created_at"),
                "token_limits_provenance": token_provenance,
                "needs_review": bool(
                    _nested_lookup(model, "needs_review")
                    if _nested_lookup(model, "needs_review") is not None
                    else provider in DISCOVERY_SYNC_PROVIDERS
                ),
            }
        )
        remote_sync_metadata = model.get("sync_metadata")
        if isinstance(remote_sync_metadata, dict):
            sync_meta.update(
                {
                    key: value
                    for key, value in remote_sync_metadata.items()
                    if key
                    in {
                        "endpoint_alias",
                        "effective_context_window",
                        "slot_count",
                        "health_checked",
                    }
                }
            )

        new_spec = dict(current_spec)
        if provider == "ollama":
            for remote_field in ("remote_model", "remote_host"):
                new_spec[remote_field] = _nested_lookup(model, remote_field)
        if decision_api is not None:
            new_spec.setdefault("decision_api", decision_api)
        # The admin UI wraps remote fields in raw. Merge only declared values;
        # missing metadata must not erase vision evidence or unrelated controls.
        provider_caps = dict(current_spec.get("provider_capabilities") or {})
        remote_provider_caps = _nested_lookup(model, "provider_capabilities")
        if isinstance(remote_provider_caps, Mapping):
            for capability, value in remote_provider_caps.items():
                if capability in {"vision_input", "audio_input"}:
                    support = value.get("support") if isinstance(value, Mapping) else value
                    if support not in ("supported", "unsupported") and not isinstance(support, bool):
                        continue
                if capability == "audio_input":
                    previous = provider_caps.get(capability)
                    if isinstance(previous, Mapping) and "formats" in previous:
                        value = dict(value) if isinstance(value, Mapping) else {"support": value}
                        value.setdefault("formats", previous["formats"])
                provider_caps[capability] = value
        if provider_caps:
            new_spec["provider_capabilities"] = provider_caps
        audio = provider_caps.get("audio_input")
        audio_support = audio.get("support") if isinstance(audio, Mapping) else audio
        if audio_support in ("supported", "unsupported") or isinstance(audio_support, bool):
            capabilities = [cap for cap in capabilities if str(cap).lower() != "audio"]
            if audio_support is True or audio_support == "supported":
                capabilities.append("audio")
        vision = provider_caps.get("vision_input")
        support = vision.get("support") if isinstance(vision, Mapping) else vision
        if provider in {"anthropic", "openai", "google"} and (support in ("supported", "unsupported") or isinstance(support, bool)):
            capabilities = [cap for cap in capabilities if str(cap).lower() != "vision"]
            if support is True or support == "supported":
                capabilities.append("vision")
        # Preserve a curated per-model token_limits sub-object across syncs.
        if isinstance(current_spec.get("token_limits"), dict):
            new_spec["token_limits"] = current_spec["token_limits"]
        new_spec.update(
            {
                "model_id": model_id,
                "name": name,
                "description": description,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "context_window": context_window,
                "pricing": _normalize_pricing_block(pricing),
                "capabilities": _dedupe_strings(capabilities),
                "supported_parameters": _dedupe_strings(supported_parameters or []),
                "parameter_constraints": (
                    dict(parameter_constraints)
                    if isinstance(parameter_constraints, dict)
                    else {}
                ),
                "verified_at": _utc_now_iso(),
                "source": _nested_lookup(model, "source", "url") or current_spec.get("source"),
                "sync_metadata": sync_meta,
            }
        )

        if provider in DISCOVERY_SYNC_PROVIDERS and sync_meta.get("needs_review"):
            new_spec["description"] = _review_description(new_spec["description"])

        return new_spec

    def _enforce_token_invariants(
        self, provider: str, provider_specs: dict[str, dict[str, Any]]
    ) -> None:
        """
        Enforce save-time token-limit invariants for one provider's specs.

        Non-positive input/output/context values raise ``ModelSyncError``
        (fail-closed). Comparable output>total or input>total violations set
        ``needs_review: true`` on the offending entry; they are never silently
        fixed.
        """

        for key, spec in provider_specs.items():
            if not isinstance(spec, dict):
                continue
            input_tokens = spec.get("input_tokens")
            output_tokens = spec.get("output_tokens")
            context_window = spec.get("context_window")

            for field_name, value in (
                ("input_tokens", input_tokens),
                ("output_tokens", output_tokens),
                ("context_window", context_window),
            ):
                if value is None:
                    continue
                if (field_name == "output_tokens" and type(value) is int and value == 0
                        and (provider == "typesafe" or isinstance(spec.get("decision_api"), dict))):
                    continue
                if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                    raise ModelSyncError(
                        f"Sync blocked: model '{provider}/{key}' has a non-positive "
                        f"{field_name}: {value!r}."
                    )

            needs_review = False
            if (
                isinstance(output_tokens, int)
                and isinstance(context_window, int)
                and output_tokens > context_window
            ):
                needs_review = True
            if (
                isinstance(input_tokens, int)
                and isinstance(context_window, int)
                and input_tokens > context_window
            ):
                needs_review = True

            if needs_review:
                sync_meta = dict(spec.get("sync_metadata", {}) or {})
                sync_meta["needs_review"] = True
                spec["sync_metadata"] = sync_meta

    def _collect_model_identifiers(self, specs: dict[str, Any]) -> set[str]:
        return set(self._collect_model_identifier_states(specs))

    def _collect_model_identifier_states(self, specs: dict[str, Any]) -> dict[str, bool]:
        identifiers: dict[str, bool] = {}
        for provider_models in (specs.get("model_specifications", {}) or {}).values():
            for key, model in (provider_models or {}).items():
                enabled = model.get("enabled", True) is not False
                key_text = str(key)
                identifiers[key_text] = identifiers.get(key_text, False) or enabled
                model_id = model.get("model_id")
                if model_id:
                    model_id_text = str(model_id)
                    identifiers[model_id_text] = identifiers.get(model_id_text, False) or enabled
        return identifiers

    def _validate_model_references(self, specs: dict[str, Any]) -> None:
        identifier_states = self._collect_model_identifier_states(specs)
        missing_references: list[str] = []
        disabled_references: list[str] = []

        def _validate_reference(path: str, model_name: str) -> None:
            if model_name not in identifier_states:
                missing_references.append(f"{path} -> {model_name}")
            elif not identifier_states[model_name]:
                disabled_references.append(f"{path} -> {model_name}")

        for alias, target in (specs.get("aliases", {}) or {}).items():
            if target:
                _validate_reference(f"aliases.{alias}", target)

        if missing_references or disabled_references:
            details = []
            if missing_references:
                details.append("missing: " + "; ".join(missing_references))
            if disabled_references:
                details.append("disabled: " + "; ".join(disabled_references))
            raise ModelSyncError(
                "Sync blocked because it would leave invalid model references: "
                + " | ".join(details)
            )

    def _create_backup(self) -> Path:
        self.backup_dir.mkdir(exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_path = self.backup_dir / f"model_specs_{timestamp}.json"
        shutil.copy2(self.specs_path, backup_path)
        return backup_path

    def _write_specs_atomic(self, specs: dict[str, Any]) -> None:
        with _SPECS_WRITE_LOCK:
            temp_path = self.specs_path.with_suffix(".json.tmp")
            payload = json.dumps(specs, indent=2, ensure_ascii=False)
            with open(temp_path, "w", encoding="utf-8") as handle:
                handle.write(payload)
                if not payload.endswith("\n"):
                    handle.write("\n")
            temp_path.replace(self.specs_path)


def mark_model_context_suspect(model_id: str, *, specs_path: Path | None = None) -> None:
    """Persist ``sync_metadata.context_suspect = true`` for a catalog entry.

    Called (fire-and-forget) after a provider reports a context overflow despite
    the local admission guard, so the entry is flagged for review (D14). Atomic
    read-modify-write of model_specs.json, then reload config. The entry is
    resolved by catalog key or by its ``model_id`` field across every provider.
    A model that cannot be located, or an already-flagged entry, is a logged
    no-op — never a crash.
    """

    identifier = str(model_id or "").strip()
    if not identifier:
        return

    path = (specs_path or MODEL_SPECS_PATH).resolve()
    # Hold the shared write lock across the whole read-modify-write so a
    # concurrent sync/delete/toggle cannot slip a stale write in between our
    # read and write and drop the suspect flag (lost-update protection).
    with _SPECS_WRITE_LOCK:
        with open(path, "r", encoding="utf-8") as handle:
            specs = json.load(handle)

        providers = specs.get("model_specifications", {}) or {}
        target: tuple[str, str] | None = None
        for provider, provider_models in providers.items():
            if not isinstance(provider_models, dict):
                continue
            for key, model_data in provider_models.items():
                if not isinstance(model_data, dict):
                    continue
                if key == identifier or str(model_data.get("model_id") or "") == identifier:
                    target = (provider, key)
                    break
            if target is not None:
                break

        if target is None:
            logger.warning(
                "mark_model_context_suspect: model '%s' not found in catalog; skipping.",
                identifier,
            )
            return

        provider, key = target
        entry = specs["model_specifications"][provider][key]
        sync_meta = dict(entry.get("sync_metadata", {}) or {})
        if sync_meta.get("context_suspect") is True:
            # Already flagged; avoid a redundant rewrite + reload.
            return
        sync_meta["context_suspect"] = True
        entry["sync_metadata"] = sync_meta

        temp_path = path.with_suffix(".json.tmp")
        payload = json.dumps(specs, indent=2, ensure_ascii=False)
        with open(temp_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
            if not payload.endswith("\n"):
                handle.write("\n")
        temp_path.replace(path)

    # Reload the in-memory catalog so the suspect flag takes effect immediately.
    from config import config  # late import: avoid an import cycle at module load

    config.reload_model_specifications()
    logger.warning(
        "Marked model '%s' (provider %s, key %s) context_suspect after a provider "
        "context overflow despite the local admission guard.",
        identifier,
        provider,
        key,
    )
