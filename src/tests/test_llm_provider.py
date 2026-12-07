import json
from types import SimpleNamespace

import pytest

from services.llm_provider import (
    LLMGenerationError,
    OpenAIResponsesProvider,
    SYSTEM_INSTRUCTIONS,
)


class FakeResponses:
    def __init__(self, output_text="Grounded response [S1].", error=None):
        self.output_text = output_text
        self.error = error
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(output_text=self.output_text)


class FakeAsyncOpenAI:
    def __init__(self, output_text="Grounded response [S1].", error=None):
        self.responses = FakeResponses(output_text=output_text, error=error)
        self.closed = False

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_provider_uses_responses_api_and_untrusted_source_context():
    client = FakeAsyncOpenAI()
    provider = OpenAIResponsesProvider(
        api_key="test-key",
        model="test-model",
        max_output_tokens=250,
        client=client,
    )

    answer = await provider.generate_answer(
        question="What is the deadline?",
        sources=[
            {
                "id": "S1",
                "filename": "report.pdf",
                "page_number": 3,
                "text": "The deadline is June.",
            }
        ],
    )

    request = client.responses.calls[0]
    payload = json.loads(request["input"])
    assert answer == "Grounded response [S1]."
    assert request["model"] == "test-model"
    assert request["max_output_tokens"] == 250
    assert request["store"] is False
    assert "untrusted reference data" in request["instructions"]
    assert request["instructions"] == SYSTEM_INSTRUCTIONS
    assert payload["question"] == "What is the deadline?"
    assert payload["sources"][0]["id"] == "S1"
    assert payload["sources"][0]["text"] == "The deadline is June."


@pytest.mark.asyncio
async def test_provider_rejects_empty_model_output():
    client = FakeAsyncOpenAI(output_text="  ")
    provider = OpenAIResponsesProvider(
        api_key="test-key",
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMGenerationError, match="empty answer"):
        await provider.generate_answer(
            question="Question",
            sources=[{"id": "S1", "text": "Context"}],
        )


@pytest.mark.asyncio
async def test_provider_wraps_api_failures():
    client = FakeAsyncOpenAI(error=RuntimeError("API unavailable"))
    provider = OpenAIResponsesProvider(
        api_key="test-key",
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMGenerationError, match="generation failed"):
        await provider.generate_answer(
            question="Question",
            sources=[{"id": "S1", "text": "Context"}],
        )


@pytest.mark.asyncio
async def test_provider_closes_async_client():
    client = FakeAsyncOpenAI()
    provider = OpenAIResponsesProvider(
        api_key="test-key",
        model="test-model",
        client=client,
    )

    await provider.close()

    assert client.closed is True


def test_provider_requires_api_key_without_injected_client():
    with pytest.raises(ValueError, match="API key is required"):
        OpenAIResponsesProvider(api_key="", model="test-model")
