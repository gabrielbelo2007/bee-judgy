from types import SimpleNamespace

import pytest

from judgy.errors import LLMError
from judgy.llm import (
    LangChainClient,
    _response_text,
    build_client,
    parse_evaluation,
)


def test_parses_fenced_json():
    evaluation = parse_evaluation('```json\n{"score": 8.5, "rationale": "good"}\n```')
    assert evaluation["score"] == 8.5
    assert evaluation["rationale"] == "good"
    assert evaluation["evidence"] == []
    assert parse_evaluation('```json{"score": 7}```')["score"] == 7.0


def test_clamps_score():
    assert parse_evaluation('{"score": 42}')["score"] == 10.0
    assert parse_evaluation('{"score": -1}')["score"] == 0.0


@pytest.mark.parametrize("body", ['{"rationale": "no score"}', '{"score": true}', '{"score": "8"}'])
def test_missing_or_invalid_score_is_an_error(body):
    with pytest.raises(ValueError, match="score"):
        parse_evaluation(body)


def test_invalid_evidence_is_an_error():
    with pytest.raises(ValueError, match="evidence"):
        parse_evaluation('{"score": 8, "evidence": "not a list"}')


def test_malformed_json_and_invalid_fields_report_the_problem():
    with pytest.raises(ValueError, match="did not return JSON"):
        parse_evaluation("not json")
    with pytest.raises(ValueError, match="must be an object"):
        parse_evaluation("[]")
    with pytest.raises(ValueError, match="rationale"):
        parse_evaluation('{"score": 8, "rationale": 1}')
    with pytest.raises(ValueError, match="red_flags"):
        parse_evaluation('{"score": 8, "red_flags": [1]}')


def test_response_text_flattens_provider_blocks():
    assert _response_text("plain") == "plain"
    assert _response_text(5) == "5"
    assert _response_text(["a", {"text": "b"}, {"content": "c"}, 3]) == "abc3"


def test_langchain_client_complete_and_validate():
    class FakeModel:
        def __init__(self):
            self.calls = []

        def invoke(self, messages):
            self.calls.append(messages)
            if isinstance(messages, str):
                return SimpleNamespace(content="pong")
            return SimpleNamespace(content=[{"type": "text", "text": "ok"}])

    model = FakeModel()
    client = LangChainClient(model)
    assert client.complete("system", "user") == "ok"
    assert [message.content for message in model.calls[0]] == ["system", "user"]
    client.validate()
    assert model.calls[-1] == "ping"


def test_langchain_client_validate_wraps_errors():
    class BrokenModel:
        def invoke(self, messages):
            raise RuntimeError("boom")

    with pytest.raises(LLMError, match="Provider validation failed: boom"):
        LangChainClient(BrokenModel()).validate()


def _llm_config(**overrides):
    return {
        "llm": {
            "provider": "openai",
            "model": "m",
            "temperature": 0.1,
            "max_retries": 2,
            "api_key_env": "BEE_JUDGY_TEST_KEY",
            "base_url": None,
            **overrides,
        }
    }


def test_build_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("BEE_JUDGY_TEST_KEY", raising=False)
    with pytest.raises(LLMError, match="Missing API key: set BEE_JUDGY_TEST_KEY"):
        build_client(_llm_config())


def test_build_client_passes_provider_options(monkeypatch):
    import langchain_google_genai
    import langchain_openai

    created = []

    class FakeChat:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            created.append(self)

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", FakeChat)
    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", FakeChat)
    monkeypatch.setenv("BEE_JUDGY_TEST_KEY", "secret")

    client = build_client(_llm_config())
    assert isinstance(client, LangChainClient)
    assert client.model is created[-1]
    assert created[-1].kwargs == {
        "model": "m",
        "temperature": 0.1,
        "api_key": "secret",
        "max_retries": 2,
    }

    client = build_client(_llm_config(provider="gemini"))
    assert client.model is created[-1]
    assert created[-1].kwargs == {
        "model": "m",
        "temperature": 0.1,
        "google_api_key": "secret",
        "max_retries": 2,
    }

    monkeypatch.delenv("BEE_JUDGY_TEST_KEY")
    client = build_client(_llm_config(provider="openai_compatible", base_url="http://localhost:8000"))
    assert client.model is created[-1]
    assert created[-1].kwargs == {
        "model": "m",
        "temperature": 0.1,
        "api_key": "not-needed",
        "max_retries": 2,
        "base_url": "http://localhost:8000",
    }
