"""Jev long-context regression coverage, isolated catalog and synthetic HTTP only."""
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from ai_service import AIService
from config import config, load_model_token_limits_file
from context_budget import ContextBudgetExceeded
from services import decision_client, typesafe_client

QUESTIONS = {"valid": {"type": "noul", "instructions": "Does the evidence support the claim?"}}
HEADER = "TypeSafe-Danger-Zone-Long-Context"
JEV_MODELS = ("jev-latest", "jev-1.13.0", "jev-1.14.0", "jev-1.16.0")


@pytest.fixture
def jev(monkeypatch):
    monkeypatch.setattr(config, "model_specs", {"model_specifications": {"typesafe": {
        name: {"model_id": name, "input_tokens": 32000, "output_tokens": 256, "context_window": 32000}
        for name in JEV_MODELS}}})
    limits = load_model_token_limits_file(
        default_path=str(Path(__file__).resolve().parents[1]/'model_limits.curated.json'),
        override_path=str(Path(__file__).parent/'absent-jev-limits.json'))
    monkeypatch.setattr(config, "MODEL_TOKEN_LIMITS", limits)
    monkeypatch.setattr(config, "TYPESAFE_API_KEY", "synthetic-key")
    monkeypatch.delenv("CONTEXT_MARGIN_CONSERVATIVE", raising=False)
    monkeypatch.delenv("CONTEXT_ADMISSION_MODE", raising=False)
    with patch.object(AIService, "_initialize_clients"):
        yield AIService()


@pytest.mark.parametrize("model", JEV_MODELS)
@pytest.mark.parametrize("length,extended", [(100, False), (100000, True)])
async def test_real_dispatch_admits_long_jev_and_sets_header(jev, model, length, extended):
    def handler(request):
        assert (request.headers.get(HEADER) == "true") is extended
        payload = json.loads(request.content)
        assert len(payload['state']) == length  # no truncation
        assert payload["model"] == model
        return httpx.Response(200, json={"model": "jev-1.14.0" if model == "jev-latest" else model, "answers": {
            "valid": {"type": "noul", "noul": 0.9}}, "usage": {"input_tokens": 100, "output_tokens": 1}})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await jev.evaluate_system_one('x'*length, QUESTIONS, model, client=http)
    assert result.answers['valid']['noul'] == 0.9


@pytest.mark.parametrize("model", ["jev-latest", "jev-1.16.0"])
def test_header_distinguishes_aggregate_and_per_question_caps(model):
    def payload(count, size):
        return {'model': model, 'state': 'Small shared state', 'questions': {
            f'q{i}': {'type': 'noul', 'instructions': 'x'*size} for i in range(count)}}
    # Each question fits the normal per-question cap; only the second request
    # exceeds the separate aggregate cap. No need to join/repeat shared evidence.
    assert typesafe_client.context_headers(payload(3, 30000)) == {}
    assert typesafe_client.context_headers(payload(5, 30000)) == {HEADER: 'true'}
    assert typesafe_client.context_headers(payload(1, 100000)) == {HEADER: 'true'}


async def test_generalized_typesafe_transport_keeps_opt_in(jev):
    info = config.get_model_info('jev-latest') | {'decision_api': {'protocol': 'systemone'}}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={
        'model': 'jev-1.14.0', 'answers': {'valid': {'type': 'noul', 'noul': 0.9}},
        'usage': {'input_tokens': 100, 'output_tokens': 0}}, headers={'X-Test-Header': request.headers.get(HEADER, '')}))) as http:
        responses = []
        async def capture(response):
            responses.append(response)
        http.event_hooks['response'] = [capture]
        await decision_client.evaluate('x'*100000, QUESTIONS, info=info, client=http)
    assert responses[0].headers['X-Test-Header'] == 'true'


@pytest.mark.parametrize("model", ["jev-latest", "jev-1.16.0"])
async def test_oversized_jev_fails_before_network(jev, model):
    http = AsyncMock(spec=httpx.AsyncClient)
    with pytest.raises(ContextBudgetExceeded):
        await jev.evaluate_system_one('x'*800000, QUESTIONS, model, client=http)
    http.post.assert_not_called()


async def test_model_apis_use_the_same_curated_jev_window(jev):
    from core.analytics_routes import get_model_info
    available = config.get_available_models()['typesafe']
    assert {model["key"] for model in available} == set(JEV_MODELS)
    for model in available:
        assert model['input_tokens'] == model['context_window'] == 262144
        detail = await get_model_info('typesafe::'+model['key'])
        assert detail['input_tokens'] == detail['context_window'] == 262144
        assert detail['has_api_key'] is True
