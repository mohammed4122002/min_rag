import pytest

from services.embedding_provider import (
    EmbeddingError,
    EmbeddingInputTooLong,
    FastEmbedProvider,
)


class FakeEmbeddingModel:
    def __init__(self, document_vectors=None, query_vectors=None, error=None):
        self.document_vectors = document_vectors or [[0.1, 0.2, 0.3]]
        self.query_vectors = query_vectors or [[0.4, 0.5, 0.6]]
        self.error = error
        self.document_calls = []
        self.query_calls = []

    def token_count(self, text):
        return len(text.split())

    def passage_embed(self, texts, batch_size=64):
        self.document_calls.append((texts, batch_size))
        if self.error:
            raise self.error
        return iter(self.document_vectors)

    def query_embed(self, texts, batch_size=1):
        self.query_calls.append((texts, batch_size))
        if self.error:
            raise self.error
        return iter(self.query_vectors)


def test_provider_loads_model_lazily_and_embeds_documents():
    models = []

    def factory(**kwargs):
        models.append(kwargs)
        return FakeEmbeddingModel(document_vectors=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    provider = FastEmbedProvider(
        model_name="test-model",
        expected_dimensions=3,
        batch_size=8,
        model_factory=factory,
    )

    assert models == []
    vectors = provider.embed_documents(["Arabic text", "English text"])

    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert models == [{"model_name": "test-model"}]


def test_provider_embeds_query_separately():
    model = FakeEmbeddingModel(query_vectors=[[0.7, 0.8, 0.9]])
    provider = FastEmbedProvider("test-model", 3, model_factory=lambda **kwargs: model)

    assert provider.embed_query("search question") == [0.7, 0.8, 0.9]
    assert model.query_calls == [(["search question"], 1)]


def test_empty_document_batch_returns_empty_without_loading_model():
    provider = FastEmbedProvider("test-model", 3, model_factory=lambda **kwargs: pytest.fail())

    assert provider.embed_documents([]) == []


def test_empty_text_is_rejected():
    provider = FastEmbedProvider("test-model", 3, model_factory=lambda **kwargs: pytest.fail())

    with pytest.raises(ValueError, match="non-empty"):
        provider.embed_documents(["valid", "  "])


def test_dimension_mismatch_is_rejected():
    model = FakeEmbeddingModel(document_vectors=[[0.1, 0.2]])
    provider = FastEmbedProvider("test-model", 3, model_factory=lambda **kwargs: model)

    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        provider.embed_documents(["text"])


def test_non_finite_embedding_value_is_rejected():
    model = FakeEmbeddingModel(document_vectors=[[0.1, float("nan"), 0.3]])
    provider = FastEmbedProvider("test-model", 3, model_factory=lambda **kwargs: model)

    with pytest.raises(EmbeddingError, match="non-finite"):
        provider.embed_documents(["text"])


def test_embedding_count_mismatch_is_rejected():
    model = FakeEmbeddingModel(document_vectors=[[0.1, 0.2, 0.3]])
    provider = FastEmbedProvider("test-model", 3, model_factory=lambda **kwargs: model)

    with pytest.raises(EmbeddingError, match="count mismatch"):
        provider.embed_documents(["one", "two"])


def test_model_failures_are_wrapped():
    model = FakeEmbeddingModel(error=RuntimeError("model crashed"))
    provider = FastEmbedProvider("test-model", 3, model_factory=lambda **kwargs: model)

    with pytest.raises(EmbeddingError, match="Document embedding"):
        provider.embed_documents(["text"])



def test_provider_rejects_text_exceeding_model_token_limit():
    model = FakeEmbeddingModel()
    provider = FastEmbedProvider(
        "test-model",
        3,
        max_input_tokens=2,
        model_factory=lambda **kwargs: model,
    )

    with pytest.raises(EmbeddingError, match="Reduce chunk size"):
        provider.embed_documents(["one two three"])



def test_provider_raises_specific_error_for_long_query():
    model = FakeEmbeddingModel()
    provider = FastEmbedProvider(
        "test-model",
        3,
        max_input_tokens=1,
        model_factory=lambda **kwargs: model,
    )

    with pytest.raises(EmbeddingInputTooLong):
        provider.embed_query("two words")
