# Embeddings, Hybrid Retrieval, and Vector Search — Architecture Decision

Status: implemented baseline. The embedding model is still a candidate and must pass a representative Arabic/English retrieval evaluation before it is called production-ready.

## Goals

- Add semantic and lexical retrieval without replacing MongoDB or breaking document ingestion.
- Treat Arabic and English as first-class evaluation languages.
- Keep embeddings local and usable without a GPU or paid embedding API.
- Preserve project isolation and active-generation filtering in every vector query.
- Keep the embedding provider replaceable.

## Current implementation

### Vector store: Qdrant

Qdrant runs as a Docker Compose service (qdrant/qdrant:v1.20.3) with persistent storage. MongoDB remains authoritative for project/document records, chunk text, and provenance.

The current collection is document_chunks_v1:

- Dense vector: 384 dimensions, cosine distance.
- Keyword payload indexes: project_id, file_id, and generation_id.
- Full-text payload index: chunk_text, configured with scoring enabled for BM25.
- Mapping fields: mongo_chunk_id, chunk_order, embedding_model, and source metadata.
- Every search is filtered by project and active generation; every delete is filtered by project and file or generation.

Qdrant stores a derived copy of chunk_text in the payload for lexical search. MongoDB remains the source of truth: search results are reloaded from MongoDB and revalidated before text is returned.

### Hybrid retrieval

The search endpoint runs two Qdrant prefetches:

1. Dense semantic retrieval using the FastEmbed query vector.
2. BM25 full-text retrieval over the indexed chunk_text payload.

Qdrant fuses the two ranked candidate lists with Reciprocal Rank Fusion (RRF). The returned score is an RRF relevance score, not a cosine similarity probability.

### Embedding provider

The default local baseline is sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2:

- 384 dimensions.
- Advertised multilingual coverage.
- 128-token input limit.
- Local inference through FastEmbed; no GPU or embedding API key is required.

The provider validates each input's token count before embedding and rejects over-limit input instead of silently accepting truncated text. Current defaults are 256 characters per chunk and 32 characters of overlap. These are conservative character-based defaults, not a guarantee that every language/text will fit; the token guard remains authoritative.

This is a baseline candidate, not a claim that it is the best Arabic retrieval model. Compare it with alternatives on labeled data before changing the default.

## Data flow

1. Extract, clean, and chunk the uploaded PDF/TXT file.
2. Persist chunks and metadata in MongoDB.
3. For registered documents, generate dense embeddings in batches through the shared FastEmbed provider.
4. Upsert generation-scoped Qdrant points with dense vectors, a derived chunk_text payload, and project/file/chunk metadata.
5. Qdrant's BM25 full-text index becomes available for the same payload text.
6. Mark the document processed and switch its active generation only after the complete vector generation has been written.
7. At query time, embed the query, run dense and BM25 prefetches, fuse with RRF, then reload chunk text from MongoDB and validate project, document status, and active generation.
8. The optional answer endpoint sends only retrieved excerpts to the configured OpenAI Responses model and returns source metadata. It does not send the full document.

## Reprocessing and consistency

Each processing attempt gets a new generation ID. The document registry's active generation is changed only after all new vectors have been written. The previous generation is then deleted best-effort.

If indexing fails, the document is marked failed, the incomplete generation is cleaned up best-effort, and the old generation is not activated. Search only includes documents whose registry status is processed and whose vector generation matches the active generation.

MongoDB and Qdrant do not share a transaction. Chunk replacement and vector indexing are multi-step operations with retry/recovery behavior; do not describe them as atomic across both databases.

## Deletion

Deletion removes Qdrant points with both project_id and file_id filters before deleting MongoDB chunks, the stored file, and the registry record. If a step fails, the registry is retained and marked failed so the operation can be retried.

## Evaluation

The repository includes:

- Metric functions for Recall@K, Precision@K, MRR@K, and nDCG@K.
- A script that calls the semantic/hybrid search endpoint against a labeled JSONL dataset.
- Dataset instructions in src/evaluation/README.md.

A representative labeled Arabic/English dataset is not included yet. Therefore, the current model and chunking settings are implemented baselines, not validated retrieval-quality claims.

Before accepting a model or chunking change:

- Include Arabic and English queries, paraphrases, exact-name/identifier queries, and unanswerable questions.
- Label relevant chunks independently of the retrieval system.
- Report language-specific and combined Recall@5, MRR@10, and nDCG.
- Record model ID/revision, dimensions, chunk size/overlap, and evaluation date.
- Re-run evaluation after changes to the model, cleaning, chunking, or retrieval settings.

## OpenAI answer generation

Answer generation is optional and requires OPENAI_API_KEY. The default model is gpt-6.2-sol. The provider uses the Responses API with store=false, instructs the model to treat retrieved excerpts as untrusted reference data, and validates that citation labels refer to retrieved sources.

Retrieved text is still transmitted to the OpenAI API when this feature is enabled. store=false does not make the processing local.

## References

- [Qdrant hybrid queries and RRF](https://qdrant.tech/documentation/search/hybrid-queries/)
- [Qdrant text search and BM25 scoring](https://qdrant.tech/documentation/search/text-search/)
- [Qdrant Docker installation](https://qdrant.tech/documentation/operations/installation/)
- [FastEmbed documentation](https://qdrant.tech/documentation/embeddings/fastembed/)
- [Multilingual MiniLM model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses/create)
