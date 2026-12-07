# Embeddings and Vector Search — Architecture Decision

Status: proposed baseline for Stage 2.7. No vector database or embedding dependency is enabled by this document alone.

## Goals

- Add semantic retrieval without replacing MongoDB or breaking the existing upload/chunk pipeline.
- Support Arabic and English as first-class evaluation languages.
- Keep local development usable without a GPU or paid embedding API.
- Preserve project isolation in every vector query and deletion.
- Make the embedding provider and model replaceable without changing route handlers.

## Decision

### Vector store: Qdrant

Run Qdrant as a separate Docker Compose service with a named persistent volume. Keep MongoDB as the source of truth for projects, documents, chunk text, and source metadata. Qdrant stores vectors plus only the payload needed for filtering and mapping results back to MongoDB.

Initial collection proposal: `document_chunks_v1`.

- Distance: cosine.
- Initial vector size: 384 only if the selected 384-dimensional baseline model passes the evaluation gate.
- Payload filter fields: `project_id`, `file_id`, `mongo_chunk_id`, `generation_id`, `chunk_order`.
- Add payload indexes for `project_id` and `file_id`.
- Every search and delete operation must include a project-scoped filter.

Qdrant's official documentation supports self-hosted Docker deployment and persistent storage. Its Python FastEmbed integration runs models locally on CPU without requiring a GPU or an embedding API.

## Embedding model candidates

### Local baseline candidate

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

- 384 dimensions.
- Model card advertises 50 languages and Apache-2.0 licensing.
- FastEmbed's supported-model registry includes this model.
- The model card reports a 128-token maximum sequence length.

This is a practical local baseline, not a claim that it is the best Arabic retrieval model. The current chunker uses character-based sizing, so Stage 2.7 must measure token lengths and prevent silent truncation before indexing.

### Comparison candidate

`intfloat/multilingual-e5-small`

- 384 dimensions.
- Uses distinct `query: ` and `passage: ` prefixes for retrieval tasks.
- Model card documents a 512-token maximum sequence length.
- Qdrant Cloud Inference lists it as a free hosted model, but this introduces a managed-service dependency and is not the default local deployment choice.

Do not switch models based on model-card claims alone. Compare both on a small Arabic/English retrieval evaluation set with known relevant chunks.

## Data flow

1. Extract, clean, and chunk the uploaded document using the existing services.
2. Persist chunks in MongoDB; MongoDB remains authoritative for chunk text and provenance.
3. Generate embeddings in batches through an `EmbeddingProvider` interface.
4. Upsert vector points into Qdrant with project/file/chunk/generation metadata.
5. Mark the document indexed only after the complete vector generation is available.
6. Search Qdrant with a mandatory `project_id` filter, then fetch the corresponding chunk records from MongoDB and re-check project ownership and document indexing state before returning text.

## Reprocessing and consistency

Do not expose partially indexed generations to retrieval.

Use a generation identifier for each processing attempt. Store it with the chunk/vector records and keep an active generation identifier on the document registry. Index the new generation completely, atomically switch the document's active generation in MongoDB, and then clean up the previous generation. A failed indexing attempt must remain retryable and must not mark the document as indexed.

The current chunk replacement implementation is staged but is not a cross-document transaction. The vector integration must preserve this limitation honestly and add explicit recovery tests; it must not claim atomicity across MongoDB and Qdrant.

## Deletion

Deletion must remove Qdrant points with both `project_id` and `file_id` filters, as well as MongoDB chunks and the stored file. The delete operation must be idempotent and retain the document registry record if a step fails, so retries remain possible.

## Stage 2.7 implementation sequence

1. Add an embedding provider interface and a FastEmbed adapter with lazy model loading.
2. Add deterministic settings for model name, dimensions, batch size, and cache directory.
3. Add unit tests for empty input, vector count, dimensions, finite values, and model failure.
4. Add Qdrant client/configuration and idempotent collection initialization.
5. Add project-scoped upsert, search, and delete operations with tests.
6. Add generation-aware indexing and integrate it into document processing/deletion.
7. Add a small Arabic/English retrieval evaluation set and record Recall@K / MRR before calling the model production-ready.

## Evaluation gate

Before accepting a model:
- Verify Arabic-to-Arabic and English-to-English retrieval.
- Include paraphrased questions and exact-name/identifier queries.
- Measure Recall@5 and MRR@10 on labeled examples.
- Confirm no input is silently truncated.
- Record model ID, revision, vector dimensions, and license.
- Re-run evaluation whenever the model, chunking strategy, or preprocessing changes.

## References

- [Qdrant FastEmbed documentation](https://qdrant.tech/documentation/embeddings/fastembed/)
- [Qdrant Docker installation](https://qdrant.tech/documentation/operations/installation/)
- [Multilingual MiniLM model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [Multilingual E5 small model card](https://huggingface.co/intfloat/multilingual-e5-small)
- [Qdrant Cloud Inference models](https://qdrant.tech/documentation/embeddings/qdrant-cloud-inference/)
