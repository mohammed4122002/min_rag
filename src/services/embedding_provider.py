"""Model-agnostic embedding interface backed by Qdrant FastEmbed."""

import math
from collections.abc import Callable, Sequence
from typing import Protocol


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails or returns invalid vectors."""


class EmbeddingInputTooLong(EmbeddingError):
    """Raised when text exceeds the configured model context window."""


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class FastEmbedProvider:
    """Generate local dense vectors lazily, without requiring a GPU or API key."""

    def __init__(
        self,
        model_name: str,
        expected_dimensions: int,
        batch_size: int = 64,
        max_input_tokens: int = 128,
        model_factory: Callable[..., object] | None = None,
    ):
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        if expected_dimensions < 1:
            raise ValueError("expected_dimensions must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_input_tokens < 1:
            raise ValueError("max_input_tokens must be positive")

        self.model_name = model_name
        self.expected_dimensions = expected_dimensions
        self.batch_size = batch_size
        self.max_input_tokens = max_input_tokens
        self._model_factory = model_factory
        self._model = None

    def _get_model(self):
        if self._model is None:
            factory = self._model_factory
            if factory is None:
                try:
                    from fastembed import TextEmbedding
                except ImportError as exc:
                    raise EmbeddingError(
                        "FastEmbed is unavailable. Install project requirements."
                    ) from exc
                factory = TextEmbedding

            try:
                self._model = factory(model_name=self.model_name)
            except Exception as exc:
                raise EmbeddingError(
                    f"Could not initialize embedding model: {self.model_name}"
                ) from exc
        return self._model

    def _validated_vectors(self, vectors, expected_count: int) -> list[list[float]]:
        try:
            result = []
            for vector in vectors:
                values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
                values = [float(value) for value in values]
                if len(values) != self.expected_dimensions:
                    raise EmbeddingError(
                        "Embedding dimension mismatch: expected "
                        f"{self.expected_dimensions}, received {len(values)}"
                    )
                if not all(math.isfinite(value) for value in values):
                    raise EmbeddingError("Embedding contains a non-finite value")
                result.append(values)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Could not read embedding model output") from exc

        if len(result) != expected_count:
            raise EmbeddingError(
                f"Embedding count mismatch: expected {expected_count}, received {len(result)}"
            )
        return result

    def _validate_token_lengths(self, model, texts: Sequence[str]) -> None:
        try:
            for text in texts:
                token_count = model.token_count(text)
                if token_count > self.max_input_tokens:
                    raise EmbeddingInputTooLong(
                        f"Input has {token_count} tokens; model limit is "
                        f"{self.max_input_tokens}. Reduce chunk size before indexing."
                    )
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Could not validate embedding input token length") from exc

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain only non-empty strings")

        try:
            model = self._get_model()
            self._validate_token_lengths(model, texts)
            vectors = model.passage_embed(
                list(texts),
                batch_size=self.batch_size,
            )
            return self._validated_vectors(vectors, len(texts))
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Document embedding generation failed") from exc

    def embed_query(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("query text must not be empty")

        try:
            model = self._get_model()
            self._validate_token_lengths(model, [text])
            vectors = model.query_embed([text], batch_size=1)
            return self._validated_vectors(vectors, 1)[0]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Query embedding generation failed") from exc
