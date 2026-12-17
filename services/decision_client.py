"""Typed decision protocols shared by hosted providers and local inference.

Model metadata is administrative configuration. Request routing selects a model
and an existing local endpoint, never an arbitrary URL or credential.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Mapping
from urllib.parse import urlsplit

import httpx

import context_budget
import json_utils as json
from ai_runtime.openrouter_provider_options import validate_openrouter_provider_options
from config import config
from local_endpoint_registry import LocalInferenceEndpoint
from services.typesafe_client import (
    TypeSafeConfigurationError as DecisionConfigurationError,
)
from services.typesafe_client import (
    TypeSafeEvaluation as DecisionEvaluation,
)
from services.typesafe_client import (
    TypeSafeRequestError as DecisionRequestError,
)
from services.typesafe_client import (
    TypeSafeResponseError as DecisionResponseError,
)
from services.typesafe_client import (
    _base_url,
    _require_finite_unit_interval,
    _validate_answers,
    _validate_usage,
    context_headers,
    validate_questions,
)

LOCAL_PROVIDERS = frozenset({"ollama", "llamacpp", "openai_compatible"})
PROTOCOLS = frozenset({"systemone", "openai_decisions", "google_decisions"})


def is_decision_model(model: str | Mapping[str, Any]) -> bool:
    """Recognize explicit catalog metadata, retaining legacy TypeSafe entries."""
    if isinstance(model, Mapping):
        info = model
    else:
        try:
            info = config.get_model_info(model, require_api_key=False)
        except RuntimeError:
            return False
    return info.get("provider") == "typesafe" or "decision_api" in info


def decision_settings(info: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the model's decision protocol without reading credentials."""
    if not is_decision_model(info):
        raise DecisionConfigurationError("The selected model is not a decision model.")
    settings = info.get("decision_api", {})
    if not isinstance(settings, Mapping):
        raise DecisionConfigurationError("decision_api must be an object.")
    if set(settings) - {"protocol", "url", "api_key_env"}:
        raise DecisionConfigurationError("Unsupported decision_api configuration field.")
    protocol = settings.get("protocol", "openai_decisions" if info.get("provider") == "openai" else "systemone")
    if not isinstance(protocol, str) or protocol not in PROTOCOLS:
        raise DecisionConfigurationError(f"Unsupported decision protocol '{protocol}'.")
    if info.get("provider") == "ollama":
        if str(info.get("model_id", "")).endswith(":cloud") or info.get("remote_model") or info.get("remote_host"):
            raise DecisionConfigurationError("Ollama cloud-backed decision models are not local inference.")
        if protocol != "systemone":
            raise DecisionConfigurationError("Ollama decisions require the System One protocol.")
    if protocol == "google_decisions" and info.get("provider") in LOCAL_PROVIDERS:
        raise DecisionConfigurationError("Google Decisions is a hosted protocol.")
    return {**settings, "protocol": protocol}


def build_decision_payload(
    state: Any, questions: Mapping[str, Any], model: str, *, protocol: str,
    provider_options: Mapping[str, Any] | None = None,
    portable_question_ids: bool = False,
) -> dict[str, Any]:
    """Render the actual request body before context admission and transport."""
    questions = validate_questions(questions)
    if portable_question_ids:
        questions, _ = _wire_questions(questions)
    if protocol == "systemone":
        return {"model": model, "state": state, "questions": questions,
                **({"provider": dict(provider_options)} if provider_options else {})}
    if provider_options:
        raise DecisionConfigurationError("Provider routing options require the OpenRouter System One protocol.")
    if protocol == "google_decisions":
        rendered = {}
        for name, question in questions.items():
            item = dict(question)
            if not isinstance(item["instructions"], str):
                item["instructions"] = json.dumps(item["instructions"], ensure_ascii=False)
            if item["type"] == "noul" and item.get("criteria"):
                item["criteria"] = {
                    "true_description": item["criteria"]["true"],
                    "false_description": item["criteria"]["false"],
                }
            rendered[name] = item
        return {"model": model, "input": state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
                "questions": rendered}
    if protocol != "openai_decisions":
        raise DecisionConfigurationError(f"Unsupported decision protocol '{protocol}'.")
    rendered = []
    for name, question in questions.items():
        kind = question["type"]
        instructions = question["instructions"]
        if not isinstance(instructions, str):
            instructions = json.dumps(instructions, ensure_ascii=False)
        item: dict[str, Any] = {"name": name, "type": kind, "instructions": instructions}
        if kind == "noul":
            item["type"] = "predicate"
            if question.get("criteria"):
                item["instructions"] += "\nBoolean criteria: " + json.dumps(question["criteria"], ensure_ascii=False)
        elif kind == "choice":
            item["choices"] = [
                {"value": key, "description": str(value)} for key, value in question["criteria"].items()
            ]
        else:
            item["levels"] = [{"label": level} for level in question["criteria"]]
        rendered.append(item)
    return {
        "model": model,
        "input": state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
        "questions": rendered,
    }


def _wire_questions(questions: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Use reversible ASCII identifiers for providers with restricted key syntax."""
    portable = all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) for name in questions)
    names = {name if portable else f"q{index}": name for index, name in enumerate(questions)}
    return {wire: questions[original] for wire, original in names.items()}, names


def _validate_local_payload(info: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    if info["provider"] != "ollama":
        return
    state = payload["state"]
    state_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    schema = json.dumps(payload["questions"], ensure_ascii=False)
    if len(state_text.encode("utf-8")) + len(schema.encode("utf-8")) > 64 * 1024:
        raise DecisionConfigurationError("Ollama decision text and schema exceed the server's 64 KiB limit.")


def build_decision_budget(
    state: Any, questions: Mapping[str, Any], model: str, *,
    call_id: str = "systemone.evaluate", info: Mapping[str, Any] | None = None,
    provider_options: Mapping[str, Any] | None = None,
) -> context_budget.RenderedCallBudget:
    """Account for the complete wire representation with zero generated output."""
    info = info if info is not None else config.get_model_info(model, require_api_key=False)
    settings = decision_settings(info)
    provider, wire_model = str(info["provider"]), str(info["model_id"])
    options = _provider_options(info, provider_options)
    body = build_decision_payload(state, questions, wire_model, protocol=settings["protocol"],
                                  provider_options=options,
                                  portable_question_ids=provider != "typesafe" or "decision_api" in info)
    _validate_local_payload(info, body)
    payload = json.dumps(body, ensure_ascii=False)
    return context_budget.RenderedCallBudget(
        provider=provider, model=model if "decision_api" in info else wire_model, call_id=call_id,
        components=[context_budget.make_payload_component(
            "system_one_request", payload, "message", provider, wire_model, hint="json",
        )], reserved_output_tokens=0, content_type_hint="json", framing="decision",
    )


def _provider_options(info: Mapping[str, Any], options: Mapping[str, Any] | None) -> dict[str, Any]:
    if options and (info["provider"] != "openrouter" or decision_settings(info)["protocol"] != "systemone"):
        raise DecisionConfigurationError("Provider routing options require OpenRouter decisions.")
    try:
        return validate_openrouter_provider_options(options)
    except ValueError as exc:
        raise DecisionConfigurationError(str(exc)) from exc


def build_decision_evidence_budget(
    state: Any, model: str, *, provider_options: Mapping[str, Any] | None = None,
) -> context_budget.RenderedCallBudget:
    """Count guaranteed evidence before Auto-QA has produced its questions.

    This is only an admission lower bound, never a dispatchable request.
    The complete questions and candidate are admitted by the later QA fanout.
    """
    info = config.get_model_info(model, require_api_key=False)
    settings = decision_settings(info)
    options = _provider_options(info, provider_options)
    _validate_local_payload(info, {"state": state, "questions": {}})
    payload = {"model": info["model_id"]}
    if settings["protocol"] == "systemone":
        payload["state"] = state
    else:
        payload["input"] = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    if options:
        payload["provider"] = options
    provider = info["provider"]
    return context_budget.RenderedCallBudget(
        provider=provider, model=model, call_id="qa.evaluate_layer", framing="decision",
        content_type_hint="json", components=[context_budget.make_payload_component(
            "decision_known_evidence", json.dumps(payload, ensure_ascii=False), "message", provider, model, hint="json",
        )],
    )


def decision_transport(
    info: Mapping[str, Any], *, endpoint: LocalInferenceEndpoint | None = None,
    api_key: str | None = None,
) -> tuple[str, dict[str, str], str]:
    """Resolve an authenticated administrative destination; never follow redirects."""
    settings = decision_settings(info)
    protocol, provider = settings["protocol"], str(info["provider"])
    if provider in LOCAL_PROVIDERS:
        if endpoint is None:
            raise DecisionConfigurationError("A local decision model requires a registered endpoint.")
        if settings.get("url") or settings.get("api_key_env") or api_key is not None:
            raise DecisionConfigurationError("Local decisions use only their registered endpoint and credentials.")
        suffix = "decisions" if protocol == "openai_decisions" else "systemone"
        base = endpoint.base_url.rstrip("/")
        if endpoint.adapter == "ollama":
            base += "/v1"
        return f"{base}/{suffix}", endpoint.authorization_header(), protocol
    if endpoint is not None:
        raise DecisionConfigurationError("A remote decision model cannot use a local endpoint.")
    defaults = {
        "typesafe": _base_url() + "/v1/systemone",
        "openrouter": "https://openrouter.ai/api/v1/decisions",
        "openai": "https://api.openai.com/v1/decisions",
        "google": "https://generativelanguage.googleapis.com/v1beta/decisions",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/decisions",
    }
    url = settings.get("url") or defaults.get(provider)
    if not isinstance(url, str):
        raise DecisionConfigurationError("This decision provider requires an administrative decision_api.url.")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment):
        raise DecisionConfigurationError("Remote decision URLs must be HTTPS without credentials, query or fragment.")
    key_env = settings.get("api_key_env")
    if settings.get("url") and not key_env:
        raise DecisionConfigurationError("A custom decision URL requires an explicit api_key_env.")
    if settings.get("url") and api_key is not None:
        raise DecisionConfigurationError("Custom decision destinations use only their dedicated api_key_env.")
    if key_env is not None and (not isinstance(key_env, str) or not key_env.isidentifier()):
        raise DecisionConfigurationError("decision_api.api_key_env must name an environment variable.")
    key = api_key if api_key is not None else os.getenv(key_env, "") if key_env else info.get("api_key", "")
    if not isinstance(key, str) or not key.strip():
        raise DecisionConfigurationError(f"Missing API key for provider '{provider}'. Set '{key_env or provider.upper() + '_API_KEY'}'.")
    headers = ({"x-goog-api-key": key.strip()} if protocol == "google_decisions"
               else {"Authorization": f"Bearer {key.strip()}"})
    return url, headers, protocol


def _google_usage(raw: Any) -> dict[str, Any]:
    """Normalize Google's Decisions usage without discarding its native fields."""
    if not isinstance(raw, Mapping):
        raise DecisionResponseError("Missing Google Decisions usage.")
    usage = _validate_usage({**raw, "input_tokens": raw.get("total_input_tokens"),
                             "output_tokens": raw.get("total_output_tokens")})
    total = raw.get("total_tokens")
    if type(total) is not int or total != usage["input_tokens"] + usage["output_tokens"]:
        raise DecisionResponseError("Inconsistent Google Decisions token counts.")
    return usage


def _openai_answers(questions: Mapping[str, Any], answers: Any) -> dict[str, Any]:
    if not isinstance(answers, list):
        raise DecisionResponseError("Decisions answers must be an array.")
    converted: dict[str, Any] = {}
    for answer in answers:
        if not isinstance(answer, Mapping):
            raise DecisionResponseError("Invalid decision answer.")
        name = answer.get("name")
        if not isinstance(name, str) or name not in questions or name in converted:
            raise DecisionResponseError("Decision answer names do not match the questions.")
        kind = questions[name]["type"]
        if answer.get("type") != ("predicate" if kind == "noul" else kind):
            raise DecisionResponseError("Decision refused or returned an unexpected answer type.")
        result = {**answer, "type": kind}
        if kind == "noul":
            result["noul"] = answer.get("probability")
        else:
            probabilities = answer.get("probabilities")
            if not isinstance(probabilities, list):
                raise DecisionResponseError("Missing decision probabilities.")
            mapped = {}
            for entry in probabilities:
                if not isinstance(entry, Mapping) or "value" not in entry:
                    raise DecisionResponseError("Invalid decision probability.")
                if kind == "score":
                    index = entry["value"]
                    if (type(index) is not int or not 0 <= index < len(questions[name]["criteria"])
                            or entry.get("label") != questions[name]["criteria"][index]):
                        raise DecisionResponseError("Score levels do not match the requested rubric.")
                key = str(entry["value"]) if kind == "score" else entry["value"]
                if not isinstance(key, str) or key in mapped:
                    raise DecisionResponseError("Invalid or duplicated decision option.")
                mapped[key] = entry.get("probability")
            result["probabilities"] = mapped
            if kind == "score":
                result["legend"] = {str(i): level for i, level in enumerate(questions[name]["criteria"])}
                from services.typesafe_client import _require_finite_unit_interval

                _require_finite_unit_interval(answer.get("confidence"), field="score confidence")
        converted[name] = result
    return converted


async def evaluate(
    state: Any, questions: Mapping[str, Any], *, info: Mapping[str, Any],
    endpoint: LocalInferenceEndpoint | None = None, api_key: str | None = None,
    timeout: float | None = None, client: httpx.AsyncClient | None = None,
    provider_options: Mapping[str, Any] | None = None,
) -> DecisionEvaluation:
    """Perform one bounded typed request, preserving usage and validating answers."""
    questions = validate_questions(questions)
    wire_questions, original_names = _wire_questions(questions)
    url, headers, protocol = decision_transport(info, endpoint=endpoint, api_key=api_key)
    payload = build_decision_payload(state, questions, str(info["model_id"]), protocol=protocol,
                                     provider_options=_provider_options(info, provider_options), portable_question_ids=True)
    _validate_local_payload(info, payload)
    if info["provider"] == "typesafe" and protocol == "systemone":
        headers.update(context_headers(payload))
    timeout = 120.0 if timeout is None else timeout
    http = client or httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False)
    usage = None
    model = None
    try:
        try:
            response = await http.post(url, headers=headers, json=payload, timeout=timeout, follow_redirects=False)
        except httpx.TransportError as exc:
            raise DecisionRequestError(f"Decision transport failed ({type(exc).__name__})") from None
        if response.status_code != 200:
            raise DecisionRequestError(f"Decision HTTP {response.status_code}", status_code=response.status_code)
        try:
            body = response.json()
        except ValueError as exc:
            raise DecisionResponseError("Invalid decision JSON response.") from exc
        if not isinstance(body, Mapping):
            raise DecisionResponseError("Invalid decision response.")
        usage = _google_usage(body.get("usage")) if protocol == "google_decisions" else _validate_usage(body.get("usage"))
        # Google's documented response does not echo the model. This is the
        # requested wire identity, not a provider-reported version.
        model = str(info["model_id"]) if protocol == "google_decisions" else body.get("model")
        answers = body.get("answers")
        if protocol == "google_decisions":
            if usage["output_tokens"] != 0:
                raise DecisionResponseError("Google Decisions unexpectedly reported generated tokens.")
            feedback = body.get("prompt_feedback")
            if isinstance(feedback, Mapping) and feedback.get("block_reason"):
                raise DecisionResponseError("Google Decisions blocked the input.")
            if isinstance(answers, Mapping):
                for name, answer in answers.items():
                    if not isinstance(answer, Mapping):
                        raise DecisionResponseError("Invalid Google Decisions answer.")
                    if name not in wire_questions or answer.get("type") != wire_questions[name]["type"]:
                        raise DecisionResponseError("Google Decisions returned an unexpected answer type.")
                    numbers = [answer.get("confidence")]
                    if answer["type"] in {"noul", "score"}:
                        numbers.append(answer.get(answer["type"]))
                    if isinstance(answer.get("probabilities"), Mapping):
                        numbers.extend(answer["probabilities"].values())
                    if any(type(value) not in (int, float) for value in numbers):
                        raise DecisionResponseError("Google Decisions probabilities and scores must be JSON numbers.")
                    _require_finite_unit_interval(answer.get("confidence"), field="confidence")
                    if answer.get("type") == "score" and (
                            not isinstance(answer.get("probabilities"), Mapping)
                            or not isinstance(answer.get("legend"), Mapping)):
                        raise DecisionResponseError("Google Decisions score requires probabilities and its rubric legend.")
        if protocol == "openai_decisions":
            answers = _openai_answers(wire_questions, answers)
        if isinstance(answers, Mapping):
            if set(answers) != set(original_names):
                raise DecisionResponseError("Decision answer names do not match the questions.")
            answers = {original_names[name]: answer for name, answer in answers.items()}
            if protocol == "openai_decisions":
                answers = {name: {**answer, "name": name} for name, answer in answers.items()}
        # Some System One APIs omit the legend. It is request metadata, not an
        # inferred result; retain the exact rubric the caller supplied.
        if isinstance(answers, Mapping):
            for name, answer in answers.items():
                if name in questions and questions[name]["type"] == "score" and isinstance(answer, Mapping):
                    expected = {str(i): level for i, level in enumerate(questions[name]["criteria"])}
                    if answer.get("legend") is not None and answer["legend"] != expected:
                        raise DecisionResponseError("Score legend does not match the requested rubric.")
            answers = {
                name: ({**answer, "legend": {str(i): level for i, level in enumerate(questions[name]["criteria"])}}
                       if name in questions and questions[name]["type"] == "score" and isinstance(answer, Mapping)
                       else answer)
                for name, answer in answers.items()
            }
        answers = _validate_answers(questions, answers, optional_choice_metadata=info["provider"] == "openrouter")
        if protocol == "google_decisions":
            for answer in answers.values():
                if answer["type"] == "score":
                    continue  # Gemini Decision 2 uses spread-aware score confidence.
                expected_confidence = (max(answer["noul"], 1 - answer["noul"]) if answer["type"] == "noul"
                                       else answer["probabilities"][answer["choice"]])
                if not math.isclose(answer["confidence"], expected_confidence, abs_tol=1e-6):
                    raise DecisionResponseError("Google Decisions confidence contradicts its probabilities.")
        if not isinstance(model, str) or not model.strip():
            raise DecisionResponseError("Decision response is missing its model identity.")
        return DecisionEvaluation(model=model, answers=answers, usage=usage)
    except DecisionResponseError as exc:
        exc.usage = usage
        exc.model = model if isinstance(model, str) else None
        raise
    finally:
        if client is None:
            await http.aclose()
