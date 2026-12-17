"""Offline decision integration: real orchestration, HTTP contract fixtures, no credentials.

Run with the dedicated venv. HTTP responses below are synthetic protocol fixtures,
not evidence of model accuracy or of a deployed provider's availability.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from ai_service import AIService
from config import config
from local_endpoint_registry import LocalEndpointRegistry, LocalInferenceEndpoint
from local_execution_policy import LocalExecutionManifest, LocalExecutionPolicyError, LocalExecutionRuntime, ManifestRoute
from models import ContentRequest
from preflight_validator import run_preflight_validation
from qa_evaluation_service import QAEvaluationService
from services.decision_client import (
    DecisionConfigurationError,
    DecisionResponseError,
    build_decision_budget,
    build_decision_payload,
    decision_transport,
    evaluate,
)

QUESTIONS = {
    "route": {"type": "choice", "instructions": "Choose", "criteria": {"yes": "Yes", "no": "No"}},
    "valid": {"type": "noul", "instructions": "Valid?", "criteria": {"true": "Valid", "false": "Invalid"}},
    "quality": {"type": "score", "instructions": "Rate", "criteria": ["Poor", "Good"]},
}


def systemone_response(payload):
    answers = {}
    for name, question in payload["questions"].items():
        kind = question["type"]
        if kind == "choice":
            options = question["criteria"]
            choice = "proceed" if "proceed" in options else next(iter(options))
            answer = {"choice": choice, "probabilities": {key: float(key == choice) for key in options}, "confidence": 1.0}
        elif kind == "noul":
            answer = {"noul": 0.1}
        else:
            top = len(question["criteria"]) - 1
            answer = {"score": float(top), "probabilities": {str(i): float(i == top) for i in range(top + 1)}}
        answers[name] = {"type": kind, **answer}
    return {"model": payload["model"], "answers": answers,
            "usage": {"input_tokens": 120, "output_tokens": 0, "cost": 0.00001}}


@pytest.fixture
def service(monkeypatch, tmp_path):
    catalog = {"model_specifications": {
        "openai": {"writer": {"model_id": "writer", "input_tokens": 32768, "output_tokens": 1024},
                   "luna-decisions": {"model_id": "gpt-6-luna", "decision_api": {"protocol": "openai_decisions"}}},
        "openrouter": {"judge": {"model_id": "microsoft/microsoft-decision-1.1", "decision_api": {}}},
        "google": {"gemini-decision-2": {"model_id": "gemini-decision-2",
                   "decision_api": {"protocol": "google_decisions"}, "input_tokens": 262144,
                   "output_tokens": 0, "pricing": {"input_per_million": 0.1, "output_per_million": 0}}},
        "ollama": {"judge-local": {"model_id": "judge-local", "decision_api": {}}},
    }}
    monkeypatch.setattr(config, "model_specs", catalog)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "synthetic-openai")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "synthetic-router")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "synthetic-google")
    registry_path = tmp_path / "endpoints.json"
    registry_path.write_text(json.dumps({"local_endpoints": {
        "gpu": {"adapter": "ollama", "base_url": "http://local.invalid:11434", "availability": "loaded"},
    }}))
    monkeypatch.setattr(config, "LOCAL_ENDPOINTS_CONFIG_PATH", str(registry_path))
    monkeypatch.setattr(config, "OLLAMA_HOST", "http://localhost:11434")
    with patch.object(AIService, "_initialize_clients"):
        service = AIService()
    endpoint = LocalInferenceEndpoint("gpu", "ollama", "http://local.invalid:11434")
    service.local_endpoint_registry = LocalEndpointRegistry((endpoint,), "test")
    service._local_endpoints = {"gpu": endpoint}
    service._local_endpoint_clients = {"gpu": object()}
    service._local_endpoint_semaphores = {"gpu": asyncio.Semaphore(1)}
    service._native_token_count = AsyncMock(return_value=None)
    service._local_resource_manager = None
    monkeypatch.setattr("services.model_sync.ModelSyncService.discover_local_endpoint", AsyncMock(
        return_value=[{"model_id": "judge-local", "availability": "loaded"}],
    ))
    return service


@pytest.mark.parametrize("model, endpoint_id, expected_url", [
    ("judge", None, "https://openrouter.ai/api/v1/decisions"),
    ("judge-local", "gpu", "http://local.invalid:11434/v1/systemone"),
    ("luna-decisions", None, "https://api.openai.com/v1/decisions"),
    ("google::gemini-decision-2", None, "https://generativelanguage.googleapis.com/v1beta/decisions"),
])
async def test_preflight_and_qa_reach_decision_http(service, monkeypatch, model, endpoint_id, expected_url):
    calls = []

    def handler(request):
        assert str(request.url) == expected_url
        if endpoint_id:
            assert "authorization" not in request.headers
        elif model == "google::gemini-decision-2":
            assert request.headers["x-goog-api-key"] == "synthetic-google"
            assert "authorization" not in request.headers
        elif model == "luna-decisions":
            assert request.headers["authorization"] == "Bearer synthetic-openai"
        else:
            assert request.headers["authorization"] == "Bearer synthetic-router"
        payload = json.loads(request.content)
        assert "messages" not in payload and "max_tokens" not in payload
        calls.append(payload)
        if model == "google::gemini-decision-2":
            assert "state" not in payload
            response = systemone_response(payload)
            response.pop("model")
            for answer in response["answers"].values():
                answer.setdefault("confidence", 0.9)
            for name, answer in response["answers"].items():
                if answer["type"] == "score":
                    answer["legend"] = {str(i): level for i, level in enumerate(payload["questions"][name]["criteria"])}
            response["usage"] = {"total_input_tokens": 120, "total_output_tokens": 0, "total_tokens": 120}
            return httpx.Response(200, json=response)
        if model == "luna-decisions":
            answers = []
            for question in payload["questions"]:
                answer = {"name": question["name"], "type": question["type"]}
                if question["type"] == "choice":
                    answer.update(choice="proceed", confidence=1.0, probabilities=[
                        {"value": option["value"], "probability": float(option["value"] == "proceed")}
                        for option in question["choices"]])
                elif question["type"] == "predicate":
                    answer["probability"] = 0.1
                else:
                    answer.update(score=5.0, confidence=1.0, probabilities=[
                        {"value": i, "label": level["label"], "probability": float(i == 5)}
                        for i, level in enumerate(question["levels"])])
                answers.append(answer)
            return httpx.Response(200, json={"model": payload["model"], "answers": answers,
                                            "usage": {"input_tokens": 120, "output_tokens": 0}})
        return httpx.Response(200, json=systemone_response(payload))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        evaluate_real = service.evaluate_system_one

        async def with_http(*args, **kwargs):
            return await evaluate_real(*args, **kwargs, client=http)

        monkeypatch.setattr(service, "evaluate_system_one", with_http)
        route = {"model": model, **({"endpoint_id": endpoint_id} if endpoint_id else {})}
        request = ContentRequest(prompt="Summarize the source", source_text="A synthetic source.",
                                 generator_model="writer", qa_models=[], qa_layers=[],
                                 llm_routing={"calls": {"preflight.validate": route}})
        result = await run_preflight_validation(service, request)
        assert result.decision == "proceed"
        scored = await QAEvaluationService(service).evaluate_content(
            content="A synthetic summary.", criteria="Faithful to source", model=model,
            layer_name="Fidelity", min_score=8.0, original_request=request, endpoint_id=endpoint_id,
        )
        assert scored.score == 10.0 and scored.passes_score
        assert scored.feedback == "scored_by_decision_model" and scored.identified_issues is None
    assert len(calls) == 2
    state = json.loads(calls[1]["input"]) if "input" in calls[1] else calls[1]["state"]
    assert state["source_text"] == request.source_text


@pytest.mark.parametrize("noul", [0.0, 0.004, 0.997, 1.0])
async def test_google_decision_native_contract_and_usage(service, noul):
    usage = []
    source = {"evidence": "Complete source with Unicode: música"}
    questions = {"válido / ?": QUESTIONS["valid"], "score": QUESTIONS["quality"]}
    budget = build_decision_budget(source, questions, "google::gemini-decision-2")

    def handler(request):
        data = json.loads(request.content)
        assert data == json.loads(budget.components[0].text)
        assert json.loads(data["input"]) == source
        assert data["questions"]["q0"]["criteria"] == {
            "true_description": "Valid", "false_description": "Invalid"}
        return httpx.Response(200, json={
            "answers": {"q0": {"type": "noul", "noul": noul, "confidence": max(noul, 1-noul)},
                        "q1": {"type": "score", "score": .75, "confidence": .91,
                               "probabilities": {"0": .25, "1": .75}, "legend": {"0": "Poor", "1": "Good"}}},
            "usage": {"total_input_tokens": 150, "total_output_tokens": 0, "total_tokens": 150,
                      "input_tokens_by_modality": [{"modality": "text", "tokens": 150}]},
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await service.evaluate_system_one(source, questions, "google::gemini-decision-2",
                                                   client=http, usage_callback=usage.append)
    assert result.answers["válido / ?"]["noul"] == noul
    assert result.answers["score"]["confidence"] == .91
    assert result.answers["score"]["legend"] == {"0": "Poor", "1": "Good"}
    assert result.usage["input_tokens_by_modality"][0]["tokens"] == 150
    assert usage[0]["input_tokens"] == 150 and usage[0]["output_tokens"] == 0
    assert usage[0]["response_model"] is None and usage[0]["model_identity_source"] == "request"
    from usage_tracking import UsageTracker

    tracker = UsageTracker(detail_level=2)
    tracker.create_callback(phase="qa", role="evaluator")(usage[0])
    assert tracker._records[0].metadata["model_identity_source"] == "request"
    assert tracker._records[0].as_query_call_dict()["metadata"]["model_identity_source"] == "request"


@pytest.mark.parametrize("problem", ["refusal", "confidence", "missing", "blocked", "usage", "total",
                                     "score_probabilities", "score_legend", "score_case", "inconsistent_confidence",
                                     "numeric_string", "unknown_id"])
async def test_google_decision_invalid_answers_fail_and_retain_valid_usage(service, problem):
    usage = []
    response = {"answers": {"q": {"type": "noul", "noul": .5, "confidence": .5}},
                "usage": {"total_input_tokens": 25, "total_output_tokens": 0, "total_tokens": 25}}
    if problem == "refusal":
        response["answers"]["q"]["type"] = "refusal"
    elif problem == "confidence":
        response["answers"]["q"]["confidence"] = True
    elif problem == "inconsistent_confidence":
        response["answers"]["q"]["confidence"] = .01
    elif problem == "numeric_string":
        response["answers"]["q"]["noul"] = "0.5"
    elif problem == "unknown_id":
        response["answers"] = {"unknown": {"confidence": .5}}
    elif problem == "missing":
        response["answers"] = {}
    elif problem == "blocked":
        response["prompt_feedback"] = {"block_reason": "SAFETY"}
    elif problem == "usage":
        response["usage"]["total_input_tokens"] = True
    elif problem == "total":
        response["usage"]["total_tokens"] = 26
    else:
        response["answers"]["q"] = {"type": "score", "score": 1, "confidence": 1,
                                    "legend": {"0": "Poor", "1": "Good"}, "probabilities": {"0": 0, "1": 1}}
        if problem == "score_case":
            response["answers"]["q"] = {"type": "Score", "score": 1, "confidence": 1}
        else:
            response["answers"]["q"].pop(problem.removeprefix("score_"))
    question = QUESTIONS["quality"] if problem.startswith("score_") else QUESTIONS["valid"]
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response))) as http:
        with pytest.raises(DecisionResponseError):
            await service.evaluate_system_one("source", {"q": question}, "google::gemini-decision-2",
                                              client=http, usage_callback=usage.append)
    if problem in {"usage", "total"}:
        assert usage == []
    else:
        assert len(usage) == 1 and usage[0]["status"] == "failed" and usage[0]["input_tokens"] == 25


async def test_google_qa_uses_the_bounded_native_dispatch(service, tmp_path):
    from decimal import Decimal

    from provider_budget import BudgetPolicy, ProviderBudget

    service.provider_budget = ProviderBudget(BudgetPolicy(
        path=tmp_path / "ledger.sqlite", limit_usd=Decimal("1"), model="writer",
        input_usd_per_million=Decimal("1"), output_usd_per_million=Decimal("1"),
        max_input_tokens=10000, max_output_tokens=1000,
        google_decision_model="gemini-decision-2", google_decision_input_usd_per_million=Decimal("0.10"),
        google_decision_max_input_tokens=262144,
    ))
    response = {"answers": {"q": {"type": "noul", "noul": .997, "confidence": .997}},
                "usage": {"total_input_tokens": 120, "total_output_tokens": 0, "total_tokens": 120}}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response))) as http:
        await service.evaluate_system_one("source", {"q": QUESTIONS["valid"]}, "google::gemini-decision-2",
                                          client=http, dispatch_call_id="qa.evaluate_layer")
    assert service.provider_budget.summary()["accounted_micro_usd"] == 12


async def test_mixed_qa_has_two_generative_judges_and_google_decision(service, monkeypatch):
    from models import QALayer
    from qa_engine import QAEngine

    config.model_specs["model_specifications"]["openai"]["writer-two"] = {
        "model_id": "writer-two", "input_tokens": 32768, "output_tokens": 1024}
    judges = ["writer", "writer-two", "google::gemini-decision-2"]
    request = ContentRequest(prompt="Summarize the source", source_text="The library has 240 books.",
                             generator_model="writer", qa_models=judges, smart_editing_mode="never")
    layer = QALayer(name="Fidelity", description="Verify the source", criteria="The library has 240 books.", min_score=8)
    service.generate_content = AsyncMock(return_value=json.dumps({
        "score": 9, "feedback": "Synthetic parser fixture", "deal_breaker": False,
    }))
    calls = []

    def handler(http_request):
        payload = json.loads(http_request.content)
        calls.append(payload)
        result = systemone_response(payload)
        result.pop("model")
        for answer in result["answers"].values():
            answer["confidence"] = .95
        for name, answer in result["answers"].items():
            if answer["type"] == "score":
                answer["legend"] = {str(i): level for i, level in enumerate(payload["questions"][name]["criteria"])}
        result["usage"] = {"total_input_tokens": 120, "total_output_tokens": 0, "total_tokens": 120}
        return httpx.Response(200, json=result)

    original = service.evaluate_system_one
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        async def with_http(*args, **kwargs):
            return await original(*args, **kwargs, client=http)
        monkeypatch.setattr(service, "evaluate_system_one", with_http)
        results, blocked = await QAEngine(ai_service=service)._evaluate_single_semantic_layer(
            content="The library has 240 books.", layer=layer, qa_models=judges, qa_model_names=judges,
            original_request=request,
        )
    assert blocked is None and len(results) == 3
    assert all(value.score >= 8 for value in results.values())
    assert service.generate_content.await_count == 2 and len(calls) == 1
    assert {call.kwargs["model"] for call in service.generate_content.await_args_list} == {"writer", "writer-two"}
    assert json.loads(calls[0]["input"])["source_text"] == request.source_text


def test_curated_zero_output_is_valid_and_zero_input_still_fails(service, monkeypatch):
    monkeypatch.setattr(config, "MODEL_TOKEN_LIMITS", {"gemini-decision-2": {
        "max_input_tokens": 262144, "max_output_tokens": 0, "max_total_context_tokens": 262144,
    }})
    config._validate_model_token_limits()
    assert config.get_model_token_limits("google::gemini-decision-2")["max_output_tokens"] == 0
    from core.context_preflight import _resolve_capacity

    assert _resolve_capacity("google::gemini-decision-2").max_output_tokens == 0
    config.MODEL_TOKEN_LIMITS["gemini-decision-2"]["max_input_tokens"] = 0
    with pytest.raises(RuntimeError, match="max_input_tokens"):
        config._validate_model_token_limits()
    config.MODEL_TOKEN_LIMITS.clear()
    config.MODEL_TOKEN_LIMITS["writer"] = {"max_output_tokens": 0}
    with pytest.raises(RuntimeError, match="max_output_tokens"):
        config._validate_model_token_limits()


async def test_openai_protocol_and_usage(service):
    usage = []

    def handler(request):
        assert str(request.url) == "https://api.openai.com/v1/decisions"
        data = json.loads(request.content)
        assert data["input"] == '{"evidence":"source"}' or json.loads(data["input"]) == {"evidence": "source"}
        assert [q["type"] for q in data["questions"]] == ["choice", "predicate", "score"]
        assert data["questions"][0]["choices"][0] == {"value": "yes", "description": "Yes"}
        assert "Boolean criteria" in data["questions"][1]["instructions"]
        return httpx.Response(200, json={
            "model": "gpt-6-luna", "answers": [
                {"name": "route", "type": "choice", "choice": "yes", "confidence": 0.9,
                 "probabilities": [{"value": "yes", "probability": 0.9}, {"value": "no", "probability": 0.1}]},
                {"name": "valid", "type": "predicate", "probability": 0.8},
                {"name": "quality", "type": "score", "score": 0.75, "confidence": 0.75,
                 "probabilities": [{"value": 0, "label": "Poor", "probability": 0.25},
                                   {"value": 1, "label": "Good", "probability": 0.75}]},
            ], "usage": {"input_tokens": 150, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 100}},
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await service.evaluate_system_one({"evidence": "source"}, QUESTIONS, "luna-decisions",
                                                   client=http, usage_callback=usage.append)
    assert result.answers["quality"]["score"] == 0.75
    assert result.answers["valid"]["noul"] == 0.8
    assert usage[0]["provider"] == "openai" and usage[0]["input_tokens"] == 150
    assert usage[0]["model"] == "luna-decisions"
    assert usage[0]["response_model"] == "gpt-6-luna"


def test_context_counts_openai_wire_payload(service):
    info = config.get_model_info("luna-decisions", require_api_key=False)
    budget = build_decision_budget({"text": "source"}, QUESTIONS, "luna-decisions")
    assert budget.provider == "openai" and budget.reserved_output_tokens == 0
    assert budget.model == "luna-decisions"
    assert json.loads(budget.components[0].text) == build_decision_payload(
        {"text": "source"}, QUESTIONS, info["model_id"], protocol="openai_decisions",
    )


@pytest.mark.parametrize("failure", ["missing", "refusal", "nan", "boolean", "distribution", "score", "usage"])
async def test_invalid_decisions_fail_closed(failure):
    payload = systemone_response({"model": "judge", "questions": QUESTIONS})
    if failure == "missing":
        payload["answers"].pop("valid")
    elif failure == "refusal":
        payload["answers"]["valid"] = {"type": "refusal"}
    elif failure in {"nan", "boolean"}:
        payload["answers"]["valid"]["noul"] = "nan" if failure == "nan" else True
    elif failure == "distribution":
        payload["answers"]["quality"]["probabilities"] = {"0": 0.1, "1": 0.1}
    elif failure == "score":
        payload["answers"]["quality"]["score"] = 0.2
    else:
        payload["usage"]["input_tokens"] = -1
    info = {"provider": "openrouter", "model_id": "judge", "api_key": "synthetic", "decision_api": {}}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as http:
        with pytest.raises(DecisionResponseError):
            await evaluate("source", QUESTIONS, info=info, client=http)


async def test_local_only_blocks_cloud_before_http(service):
    runtime = LocalExecutionRuntime.create(session_id="test", manifest=LocalExecutionManifest(
        routes=(ManifestRoute(call_id="preflight.validate", route_ordinal=0, provider="ollama",
                              endpoint_id="gpu", model_id="judge-local"),), manifest_hash="test",
    ))
    http = AsyncMock(spec=httpx.AsyncClient)
    with pytest.raises((LocalExecutionPolicyError, DecisionConfigurationError)):
        await service.evaluate_system_one("source", QUESTIONS, "judge", local_execution=runtime,
                                          dispatch_call_id="preflight.validate", client=http)
    http.post.assert_not_called()


async def test_local_gpu_slot_is_held_during_http(service):
    events = []

    @asynccontextmanager
    async def admission(endpoint_id):
        events.append("enter:" + endpoint_id)
        yield
        events.append("exit")

    service._local_resource_manager = SimpleNamespace(admission=admission)

    def handler(request):
        assert events == ["enter:gpu"]
        assert service._local_endpoint_semaphores["gpu"].locked()
        return httpx.Response(200, json=systemone_response(json.loads(request.content)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        await service.evaluate_system_one("source", QUESTIONS, "judge-local", endpoint_id="gpu", client=http)
    assert events == ["enter:gpu", "exit"]
    assert not service._local_endpoint_semaphores["gpu"].locked()


def test_custom_destination_never_reuses_provider_key(monkeypatch):
    info = {"provider": "openai", "model_id": "judge", "api_key": "must-not-leak",
            "decision_api": {"url": "https://private.example/v1/decisions"}}
    with pytest.raises(DecisionConfigurationError, match="api_key_env"):
        decision_transport(info)
    info["decision_api"]["api_key_env"] = "PRIVATE_DECISION_KEY"
    monkeypatch.setenv("PRIVATE_DECISION_KEY", "synthetic-private")
    _, headers, _ = decision_transport(info)
    assert headers == {"Authorization": "Bearer synthetic-private"}


async def test_decision_model_cannot_generate_chat(service):
    with pytest.raises(DecisionConfigurationError, match="does not generate text"):
        await service.generate_content("source", "judge")


async def test_decision_qa_does_not_discard_media(service):
    with pytest.raises(DecisionConfigurationError, match="media"):
        await QAEvaluationService(service).evaluate_content(
            content="source", criteria="Read the image", model="judge", layer_name="Vision",
            min_score=8, input_images=[object()],
        )


@pytest.mark.parametrize("model,endpoint_id", [("judge", None), ("judge-local", "gpu")])
async def test_cancelled_decision_never_dispatches(service, model, endpoint_id):
    http = AsyncMock(spec=httpx.AsyncClient)
    token = SimpleNamespace(any_cancelled=AsyncMock(return_value=True))
    with pytest.raises(asyncio.CancelledError):
        await service.evaluate_system_one("source", QUESTIONS, model, endpoint_id=endpoint_id,
                                         client=http, cancellation_token=token)
    http.post.assert_not_called()


async def test_decision_overflow_uses_alias_capacity_before_http(service, monkeypatch):
    from context_budget import ContextBudgetExceeded

    monkeypatch.setattr(config, "CONTEXT_ADMISSION_MODE", "enforce")
    monkeypatch.setenv("CONTEXT_ADMISSION_MODE", "enforce")
    monkeypatch.setattr(type(config), "get_model_token_limits", lambda self, model: {
        "provider": "openai", "model": model, "max_input_tokens": 64,
        "max_total_context_tokens": 64, "max_output_tokens": 0,
        "output_accounting": "separate", "reasoning_accounting": "within_output",
        "provenance": "manual_curated", "verified_at": "2026-12-15",
    } if model == "luna-decisions" else None)
    http = AsyncMock(spec=httpx.AsyncClient)
    with pytest.raises(ContextBudgetExceeded):
        await service.evaluate_system_one("large source " * 1000, QUESTIONS, "luna-decisions", client=http)
    http.post.assert_not_called()


@pytest.mark.parametrize("adapter,base", [
    ("llamacpp", "http://llama.invalid:8080/v1"),
    ("openai_compatible", "http://vllm.invalid:8000/v1"),
])
async def test_registered_compatible_decision_endpoint(adapter, base):
    endpoint = LocalInferenceEndpoint("local", adapter, base)
    info = {"provider": adapter, "model_id": "nemotron", "decision_api": {}}

    def handler(request):
        assert str(request.url) == base + "/systemone"
        assert "authorization" not in request.headers
        return httpx.Response(200, json=systemone_response(json.loads(request.content)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await evaluate("source", QUESTIONS, info=info, endpoint=endpoint, client=http)
    assert result.answers["quality"]["score"] == 1.0


async def test_unknown_local_endpoint_never_dispatches_to_cloud(service):
    http = AsyncMock(spec=httpx.AsyncClient)
    with pytest.raises(DecisionConfigurationError, match="Unknown local"):
        await service.evaluate_system_one("private evidence", QUESTIONS, "judge", endpoint_id="missing", client=http)
    http.post.assert_not_called()


async def test_ledger_rejects_custom_typesafe_destination(service):
    from provider_budget import ProviderBudgetError

    config.model_specs["model_specifications"]["typesafe"] = {"jev-latest": {
        "model_id": "jev-latest", "decision_api": {"url": "https://elsewhere.invalid", "api_key_env": "CUSTOM_KEY"},
    }}
    service.provider_budget = SimpleNamespace(policy=SimpleNamespace(typesafe_model="jev-latest"))
    http = AsyncMock(spec=httpx.AsyncClient)
    with pytest.raises(ProviderBudgetError, match="spend bound"):
        await service.evaluate_system_one("private evidence", QUESTIONS, "jev-latest", client=http)
    http.post.assert_not_called()


def test_decision_alias_cannot_shadow_chat_or_inherit_chat_capacity(service, monkeypatch):
    config.model_specs["model_specifications"]["openai"] = {
        "luna-decisions": {"model_id": "gpt-6-luna", "decision_api": {}, "token_limits": {
            "max_input_tokens": 4096, "max_total_context_tokens": 4096, "provenance": "manual_curated"}},
        "gpt-6-luna": {"model_id": "gpt-6-luna"},
    }
    monkeypatch.setattr(config, "MODEL_TOKEN_LIMITS", {"gpt-6-luna": {
        "max_input_tokens": 922000, "max_total_context_tokens": 1050000}})
    assert "decision_api" not in config.get_model_info("gpt-6-luna", require_api_key=False)
    assert "decision_api" not in config.get_model_info("openai::gpt-6-luna", require_api_key=False)
    assert config.get_model_token_limits("openai::luna-decisions")["max_input_tokens"] == 4096


@pytest.mark.parametrize("entrypoint", ["tools", "logprobs"])
async def test_decision_alias_cannot_reach_other_generation_paths(service, entrypoint):
    with pytest.raises(DecisionConfigurationError, match="does not generate text"):
        if entrypoint == "tools":
            await service.call_ai_with_validation_tools("source", "luna-decisions", lambda _: None)
        else:
            await service.generate_with_logprobs("source", "luna-decisions")


@pytest.mark.parametrize("extra", [{"model_id": "clef:cloud"}, {"remote_model": "clef"}, {"remote_host": "https://ollama.com"}])
def test_ollama_cloud_is_not_a_local_decision(extra):
    info = {"provider": "ollama", "model_id": "alias", "decision_api": {}, **extra}
    with pytest.raises(DecisionConfigurationError, match="cloud-backed"):
        build_decision_budget("private evidence", QUESTIONS, "alias", info=info)


async def test_ollama_remote_alias_discovered_before_inference(service, monkeypatch):
    monkeypatch.setattr("services.model_sync.ModelSyncService.discover_local_endpoint", AsyncMock(return_value=[
        {"model_id": "judge-local", "availability": "loaded", "remote_model": "clef"},
    ]))
    http = AsyncMock(spec=httpx.AsyncClient)
    with pytest.raises(DecisionConfigurationError, match="cloud-backed"):
        await service.evaluate_system_one("private evidence", QUESTIONS, "judge-local", endpoint_id="gpu", client=http)
    http.post.assert_not_called()


def test_ollama_byte_limit_is_checked_before_token_admission(service):
    with pytest.raises(DecisionConfigurationError, match="64 KiB"):
        build_decision_budget("x" * (64 * 1024), QUESTIONS, "judge-local")


async def test_openrouter_optional_metadata_and_portable_question_ids(service):
    questions = {"¿Precisión factual?" * 10: QUESTIONS["route"]}

    def handler(request):
        payload = json.loads(request.content)
        assert list(payload["questions"]) == ["q0"]
        assert payload["provider"] == {"allow_fallbacks": False}
        return httpx.Response(200, json={"model": "judge", "answers": {
            "q0": {"type": "choice", "choice": "yes"}}, "usage": {"input_tokens": 10, "output_tokens": 0}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await service.evaluate_system_one("source", questions, "judge", client=http,
                                                   provider_options={"allow_fallbacks": False})
    assert list(result.answers) == list(questions)
    assert "probabilities" not in next(iter(result.answers.values()))


async def test_decision_admission_never_sends_evidence_to_native_counter(service):
    import context_budget
    from context_budget import CapacityConfidence, TokenLimitsResolution

    budget = build_decision_budget("private evidence " * 100, QUESTIONS, "judge")
    initial = await context_budget.evaluate_call_admission(budget)
    limits = TokenLimitsResolution(model=budget.model, provider=budget.provider,
                                   max_input_tokens=int(initial.serialized_input_tokens / 0.95),
                                   max_total_context_tokens=None, max_output_tokens=0,
                                   output_accounting="separate", reasoning_accounting="within_output",
                                   confidence=CapacityConfidence.VERIFIED, provenance="manual_curated")
    native = AsyncMock(return_value=100)
    await context_budget.evaluate_call_admission(budget, limits=limits, native_counter=native)
    native.assert_not_called()


async def test_real_generate_admission_uses_typed_payloads(service, monkeypatch):
    from core.generation.request_admission import _build_receptors
    from models import QALayer

    request = ContentRequest(prompt="Summarize source", generator_model="writer", max_tokens=50,
                             qa_models=["judge"], qa_layers=[QALayer(name="Fidelity", description="Verify", criteria="Be faithful")],
                             shared_context="Shared evidence.")
    receptors = await _build_receptors(
        request, request_fields_set=set(), preflight_model="judge", preflight_will_run=True,
        preflight_max_tokens=8192, auto_qa_requested=False, auto_qa_model=None, auto_qa_max_tokens=6000,
        qa_mandatory=True, preflight_image_info=None, alias_registry=None,
    )
    typed = [item for item in receptors if item.call_id in {"qa.evaluate_layer", "preflight.validate"}]
    assert len(typed) == 2
    for receptor in typed:
        assert receptor.budget.reserved_output_tokens == receptor.budget.thinking_budget_tokens == 0
        assert receptor.budget.framing == "decision"
        assert len(receptor.budget.components) == 1
        assert json.loads(receptor.budget.components[0].text)["state"]["shared_context"] == "Shared evidence."


@pytest.mark.parametrize("media", ["images", "audios"])
async def test_mixed_qa_jury_rejects_media_before_any_evaluator(service, media):
    from models import QALayer
    from qa_engine import QAEngine

    engine = QAEngine(ai_service=service)
    engine.evaluate_content = AsyncMock()
    layer = QALayer(name="Evidence", description="Verify", criteria="Read all evidence",
                    include_input_images=media == "images", include_input_audio=media == "audios")
    request = ContentRequest(prompt="Review the evidence", generator_model="writer", qa_models=["judge", "writer"])
    with pytest.raises(DecisionConfigurationError, match="text evidence"):
        await engine._evaluate_single_semantic_layer(
            content="Candidate", layer=layer, qa_models=["judge", "writer"], qa_model_names=["judge", "writer"],
            original_request=request, **{"input_" + media: [SimpleNamespace(estimated_tokens=100)]},
        )
    engine.evaluate_content.assert_not_called()


async def test_refused_decision_preserves_usage_and_unknown_byok_total(service):
    from usage_tracking import UsageTracker

    tracker = UsageTracker(detail_level=2)
    callback = tracker.create_callback(phase="qa", role="evaluator")
    payload = {"model": "served-judge", "answers": {"route": {"type": "refusal"}},
               "usage": {"input_tokens": 30, "output_tokens": 0, "cost": 0.0007}}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as http:
        with pytest.raises(DecisionResponseError):
            await service.evaluate_system_one("source", {"route": QUESTIONS["route"]}, "judge",
                                              client=http, usage_callback=callback)
    assert len(tracker._records) == 1
    record = tracker._records[0]
    assert record.status == "failed" and record.input_tokens == 30
    assert record.cost_usd is None
    assert record.metadata["provider_credits_usd"] == 0.0007
    assert record.metadata["requested_model"] == "judge" and record.metadata["response_model"] == "served-judge"


def test_per_request_price_survives_sync_and_estimation(service):
    from services.model_sync import _normalize_pricing_block, openrouter_pricing_from_remote
    from usage_tracking import UsageTracker

    pricing = _normalize_pricing_block(openrouter_pricing_from_remote({"prompt": "0", "completion": "0", "request": "0.000001"}))
    config.model_specs["model_specifications"]["openrouter"]["judge"]["pricing"] = pricing
    assert UsageTracker(detail_level=2)._estimate_cost("judge", 100, 0) == 0.000001
    pricing["per_request"] = None
    assert UsageTracker(detail_level=2)._estimate_cost("judge", 100, 0) is None


@pytest.mark.parametrize("problem", ["label", "index", "confidence"])
async def test_openai_score_metadata_must_match_the_rubric(service, problem):
    answer = {"name": "quality", "type": "score", "score": 1.0, "confidence": 1.0, "probabilities": [
        {"value": 0, "label": "Poor", "probability": 0.0}, {"value": 1, "label": "Good", "probability": 1.0}]}
    if problem == "label":
        answer["probabilities"][0]["label"] = "Good"
    elif problem == "index":
        answer["probabilities"][0]["value"] = False
    else:
        answer["confidence"] = True
    payload = {"model": "gpt-6-luna", "answers": [answer], "usage": {"input_tokens": 10, "output_tokens": 0}}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as http:
        with pytest.raises(DecisionResponseError):
            await service.evaluate_system_one("source", {"quality": QUESTIONS["quality"]}, "luna-decisions", client=http)


def test_question_ids_and_types_are_lossless():
    from services.typesafe_client import validate_questions

    questions = validate_questions({"a": {"type": "NOUL", "instructions": "Valid?"},
                                    "a ": {"type": "nouL", "instructions": "Complete?"}})
    assert list(questions) == ["a", "a "]
    assert all(question["type"] == "noul" for question in questions.values())
    assert len(build_decision_payload("source", questions, "judge", protocol="openai_decisions")["questions"]) == 2
    with pytest.raises(DecisionConfigurationError):
        validate_questions({"choice": {"type": "choice", "instructions": "Choose", "criteria": {1: "Yes", 2: "No"}}})


def test_custom_destination_rejects_an_injected_provider_key(monkeypatch):
    monkeypatch.setenv("CUSTOM_DECISION_KEY", "custom-key")
    info = {"provider": "openai", "model_id": "judge", "decision_api": {
        "url": "https://private.invalid/v1/decisions", "api_key_env": "CUSTOM_DECISION_KEY"}}
    with pytest.raises(DecisionConfigurationError, match="dedicated"):
        decision_transport(info, api_key="provider-key")


@pytest.mark.parametrize("extra", [{"cost": True}, {"cost": -1}, {"input_tokens_details": {"cached_tokens": 11}}])
def test_invalid_usage_extras_fail_closed(extra):
    from services.typesafe_client import _validate_usage

    with pytest.raises(DecisionResponseError):
        _validate_usage({"input_tokens": 10, "output_tokens": 0, **extra})


@pytest.mark.parametrize("base", ["", "http://legacy-proxy.invalid"])
async def test_legacy_typesafe_destination_keeps_its_contract(service, monkeypatch, base):
    config.model_specs["model_specifications"]["typesafe"] = {"jev-latest": {"model_id": "jev-latest"}}
    monkeypatch.setattr(config, "TYPESAFE_BASE_URL", base)
    monkeypatch.setattr(config, "TYPESAFE_API_KEY", "synthetic-typesafe")

    def handler(request):
        assert str(request.url) == (base or "https://api.typesafe.ai") + "/v1/systemone"
        return httpx.Response(200, json=systemone_response(json.loads(request.content)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await service.evaluate_system_one("source", {"route": QUESTIONS["route"]}, "jev-latest", client=http)
    assert result.answers["route"]["choice"] == "yes"


def test_autoqa_evidence_floor_enforces_local_limits_and_options(service):
    from services.decision_client import build_decision_evidence_budget

    with pytest.raises(DecisionConfigurationError, match="64 KiB"):
        build_decision_evidence_budget({"source_text": "x" * (64 * 1024)}, "judge-local")
    with pytest.raises(DecisionConfigurationError, match="OpenRouter"):
        build_decision_evidence_budget("source", "luna-decisions", provider_options={"allow_fallbacks": False})
