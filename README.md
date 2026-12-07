# Mini RAG API — FastAPI Document Upload and Text Chunking

A lightweight **FastAPI document-ingestion API** for Retrieval-Augmented Generation (RAG) workflows. Upload PDF and text files, organize them by project, extract their text, split it into chunks, and store project/chunk records in MongoDB.

> **Project status:** Registered document processing, generation-aware Qdrant indexing, project-scoped semantic search, and optional grounded answer generation with source citations are implemented. Reranking, evaluation on a representative labeled Arabic/English dataset, user accounts/membership, and advanced quotas are still under development.

## Features

- FastAPI REST API with interactive OpenAPI documentation.
- Project-based storage for uploaded documents.
- PDF and UTF-8 plain-text extraction through a dedicated document extraction service.
- PDF page metadata and source metadata preserved for downstream chunking.
- Clear extraction errors for missing, unsupported, empty, or unreadable documents.
- Configurable file validation, upload size, chunk size, and overlap.
- LangChain text splitting with source metadata.
- MongoDB storage for projects and text chunks.
- MongoDB indexes initialized when the API starts.
- Persistent project-scoped document registry with SHA-256 upload checksums and lifecycle status.
- Paginated document listing and safe project-scoped document deletion.
- Processing/deletion lifecycle claims to reject conflicting operations on the same registered document.
- File-scoped chunk replacement when reprocessing a document.
- Lazy-loaded local multilingual embeddings through FastEmbed (no GPU or paid embedding API required).
- Automatic embedding and Qdrant indexing for registered documents after chunk persistence.
- Generation-aware vector point IDs and active-generation tracking to avoid exposing partial re-indexing results.
- Project-scoped Qdrant deletion before MongoDB chunk/file deletion.
- Hybrid dense semantic + BM25 lexical search using Reciprocal Rank Fusion (RRF), with active-generation filtering and MongoDB ownership revalidation.
- Optional grounded answer generation through the OpenAI Responses API, with source-only instructions and citation validation.
- Project API-key authentication with hashed key storage, rotation, and an admin-only legacy-key issuance path.
- MongoDB-backed fixed-window rate limits per project and per client IP for project creation, with Retry-After responses.

## Requirements

- Python 3.10+
- Docker Desktop (for local MongoDB and Qdrant)
- Dependencies from `src/requirements.txt`

## Getting started on Windows

Run these commands in PowerShell from the repository root.

### 1. Create the Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r src\requirements.txt
```

### 2. Configure the environment

```powershell
if (-not (Test-Path src\.env)) {
    Copy-Item src\.env.example src\.env
}
```

The example configuration is for local development. The MongoDB container runs without authentication and is bound to localhost only. Do not expose this configuration to a public server.

### 3. Start MongoDB and Qdrant

```powershell
docker compose -f docker/docker-compose.yml up -d
```

MongoDB is exposed locally at port `27007` and persists data in the `mongodata` volume. Qdrant is exposed locally at ports `6333` (HTTP) and `6334` (gRPC), with vector data persisted in the `qdrantdata` volume. Its local dashboard is available at `http://127.0.0.1:6333/dashboard`.

### 4. Start the API

```powershell
Set-Location src
..\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

The server listens at `http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` to try the endpoints. Press `Ctrl+C` in the server terminal to stop it.

To stop MongoDB and Qdrant while preserving their data:

```powershell
docker compose -f docker/docker-compose.yml stop
```

Keep API keys private and do not commit `.env`.

## Configuration

The application reads these settings from `src/.env`:

| Setting | Description |
| --- | --- |
| `APP_NAME` | Application name. |
| `APP_VERSION` | Application version. |
| `OPENAI_API_KEY` | Optional; enables grounded answer generation. Local embeddings and semantic search do not use it. |
| `OPENAI_MODEL` | OpenAI Responses model; default is `gpt-6.2-sol`. |
| `OPENAI_MAX_OUTPUT_TOKENS` | Maximum generated answer tokens. |
| `AUTH_REQUIRED` | Requires X-Project-Key on data endpoints; defaults to true. |
| `PROJECT_ADMIN_KEY` | Optional admin secret used only to issue keys for legacy projects without a key. |
| `REQUESTS_PER_IP` | Failed/missing project-key requests allowed per client IP per window; default 120. |
| `RATE_LIMIT_REQUESTS` | Data requests allowed per project per fixed window; default 60. |
| `RATE_LIMIT_WINDOW_SECONDS` | Project rate-limit window in seconds; default 60. |
| `PROJECT_CREATE_REQUESTS` | Project creations allowed per client IP per window; default 5. |
| `PROJECT_CREATE_WINDOW_SECONDS` | Project-creation rate-limit window; default 3600 seconds. |
| `EMBEDDING_MODEL` | FastEmbed model ID used for local document/query embeddings. |
| `EMBEDDING_DIMENSIONS` | Expected vector dimensions; must match the selected model and Qdrant collection. |
| `EMBEDDING_BATCH_SIZE` | Number of texts embedded per batch. |
| `EMBEDDING_MAX_TOKENS` | Maximum token count accepted for each text/query before embedding; default is 128 for the baseline model. |
| `QDRANT_URL` | Qdrant HTTP endpoint. |
| `QDRANT_API_KEY` | Optional Qdrant API key for secured/managed deployments. |
| `QDRANT_COLLECTION_NAME` | Versioned Qdrant collection name. |
| `FILE_ALLOWED_TYPES` | Allowed MIME types: `text/plain` and `application/pdf`. |
| `FILE_MAX_SIZE` | Maximum upload size in megabytes. |
| `FILE_DEFAULT_CHUNK_SIZE` | Number of bytes read per upload operation. |
| `MONGODB_URL` | MongoDB connection URI. |
| `MONGODB_DATABASE` | MongoDB database name. |

For a secured or remote MongoDB deployment, configure authentication and network access separately; do not reuse the unauthenticated local-development URI.

> **Security limitation:** The API does not yet implement user authentication or project ownership authorization. A `project_id` is a namespace, not a secret or access-control mechanism. Project-scoped database filters prevent cross-project mistakes inside the data layer, but they do not prove that a caller owns a project. Do not expose upload, list, process, or delete endpoints to the public internet until authentication, authorization, and rate limiting are implemented.

## API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/v1/` | Return the configured application name and version. |
| `POST` | `/api/v1/data/upload/{project_id}` | Validate and upload a PDF or TXT document. |
| `POST` | `/api/v1/data/process/{project_id}` | Extract, clean, split, persist chunks, generate embeddings, and index registered documents in Qdrant. |
| `GET` | `/health/live` | Liveness probe; confirms the API process is responding. |
| `GET` | `/health/ready` | Readiness probe; checks MongoDB and Qdrant. OpenAI is optional. |
| `POST` | `/api/v1/projects` | Create a project and return its project API key once. |
| `POST` | `/api/v1/projects/{project_id}/rotate-key` | Rotate a project's API key; requires its current key. |
| `POST` | `/api/v1/projects/{project_id}/issue-key` | Issue a key for a legacy project; requires PROJECT_ADMIN_KEY. |
| `GET` | `/api/v1/data/list/{project_id}` | List registered documents for a project with pagination and lifecycle metadata. Requires X-Project-Key when authentication is enabled. |
| `POST` | `/api/v1/data/search/{project_id}` | Return hybrid dense+BM25 ranked, project-scoped chunks for a natural-language query. Requires X-Project-Key when authentication is enabled. |
| `POST` | `/api/v1/data/answer/{project_id}` | Generate a grounded answer from retrieved chunks with source citations; requires `OPENAI_API_KEY` and X-Project-Key when authentication is enabled. |
| `DELETE` | `/api/v1/data/{project_id}/{file_id}` | Delete one registered document's vectors, project-scoped chunks, stored file, and registry record. |

### Test with Swagger UI

1. Open `http://127.0.0.1:8000/docs`.
2. Expand `POST /api/v1/data/upload/{project_id}` and click **Try it out**.
3. Enter a project ID such as `demo`, choose a `.txt` or `.pdf` file, and click **Execute**.
4. Copy the `file_id` from the successful response.
5. Expand `POST /api/v1/data/process/{project_id}`, click **Try it out**, and use the same project ID.
6. Submit the copied file ID and chunk options:

   ```json
   {
     "file_id": "FILE_ID_FROM_UPLOAD",
     "chunk_size": 256,
     "overlap_size": 32,
     "do_reset": true
   }
   ```

7. Expand `POST /api/v1/data/search/{project_id}` and submit a natural-language query:

   ```json
   {
     "query": "What does the document say about the main topic?",
     "top_k": 5
   }
   ```

   The response contains hybrid relevance scores, filenames, page numbers, and ranked chunks. Scores are RRF fusion scores, not cosine similarity. It is not an LLM-generated answer.

When `do_reset` is `true`, the API replaces only the chunks belonging to the specified file inside the specified project. It does not intentionally delete chunks belonging to other files in that project. The replacement first stores the new chunks under a temporary batch marker, then removes the previous chunks for that file. If inserting the new chunks fails, the staged chunks are cleaned up and the previous chunks are retained.

This is a staged replacement, not a MongoDB multi-document transaction. A process or machine crash between staging and cleanup can leave both old and new generations. Also, MongoDB `delete_many` is not atomic across all matching documents, so an error during the deletion step can leave the previous generation partially deleted. Registered documents use a conditional lifecycle claim to reject concurrent processing/deletion attempts, but this does not make the underlying multi-step replacement transactional.

Registered documents move through `uploaded`, `processing`, `processed`, and `failed` states; `deleting` is used while a delete operation is active. A registered document becomes `processed` only after its chunks are embedded and the complete vector generation is stored in Qdrant. A document cannot be claimed for deletion while it is processing, and a second processing request is rejected while processing or deleting is active. Documents uploaded before the registry was introduced remain processable, but they do not appear in the registry listing and cannot use the registry-backed delete endpoint.

Deletion is deliberately scoped by both project and file ID. It removes matching Qdrant vectors first, then MongoDB chunks, the stored file, and finally the registry record. These operations span MongoDB and the local filesystem and are not a single transaction. If a step fails, the registry record is retained with a failure status so the operation can be investigated and retried; already completed deletion steps are designed to be repeatable.

When `do_reset` is `false`, processing appends chunks and repeated requests can create duplicates. Registered-document processing requests are serialized by a conditional lifecycle claim, but appending is still an explicit opt-in behavior.

## Test with PowerShell

Replace the example file path with a file on your computer.

```powershell
$upload = curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/data/upload/demo" -F "file=@C:\path\to\document.txt"
$uploadResult = $upload | ConvertFrom-Json
$uploadResult

$body = @{
    file_id = $uploadResult.file_id
    chunk_size = 256
    overlap_size = 32
    do_reset = $true
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/data/process/demo" -Method Post -ContentType "application/json" -Body $body
```

## Automated tests

The GitHub Actions workflow runs Python compilation and the test suite against a temporary MongoDB service on pushes to `main` and pull requests targeting `main`.

Run the tests locally from the `src` directory after configuring `MONGODB_URL` and starting MongoDB:

```powershell
..\.venv\Scripts\python.exe -m pytest -q tests
```

Document extraction unit tests cover UTF-8 text, PDF page metadata, unsupported extensions, missing files, empty extraction results, and loader failures.

## Health checks and request tracing

- GET /health/live is a lightweight liveness probe.
- GET /health/ready checks MongoDB and the configured Qdrant collection; it returns HTTP 503 if either required dependency is unavailable. OpenAI is optional and does not make the API unready.
- Every HTTP response includes an X-Request-ID header. Completion logs include request ID, method, path, status, and duration; request bodies and API-key headers are not logged.

Use /health/ready as the container or deployment readiness probe and /health/live as the liveness probe.

## Project API keys

Project-key authentication is enabled by default. Create a project before uploading documents; the API key is returned once and only its SHA-256 hash is stored in MongoDB.

From PowerShell:

```powershell
$project = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/projects" -ContentType "application/json" -Body '{"project_id":"demoProject"}'
$project.api_key | Set-Clipboard
$headers = @{ "X-Project-Key" = $project.api_key }
```

Use the header for all data routes (upload, list, process, search, answer, and delete). Example:

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/api/v1/data/list/demoProject" -Headers $headers
```

Rotate a key with the current X-Project-Key header. The previous key becomes invalid immediately. For a legacy project that has no key, configure a strong PROJECT_ADMIN_KEY in the environment and call the issue-key endpoint with the X-Project-Admin-Key header. Never commit either secret.

Set AUTH_REQUIRED=false only for isolated local development. Keep it true in any shared or deployed environment. Project keys provide project-level access control, not user accounts or membership management. Data requests use a MongoDB-backed fixed-window limit (60 requests per 60 seconds by default); all data requests are also limited to 120 per client IP per window; project creation is limited to 5 requests per hour per client IP. Exceeding a limit returns HTTP 429 with Retry-After. User identity, membership, and plan-based quotas remain future security work.

## Retrieval evaluation

A labeled evaluation runner is available at [`src/evaluation/README.md`](src/evaluation/README.md). Create a JSONL dataset with each query and its relevant MongoDB chunk IDs, then run it against the API:

```powershell
cd src
python -m scripts.evaluate_retrieval --dataset .\evaluation\my_queries.jsonl --project-id projectA --top-k 5 --output .\evaluation\report.json
```

The report includes Recall@K, Precision@K, MRR@K, and nDCG@K. The repository does not include a representative labeled Arabic/English dataset yet, so these metrics must be measured on your own labeled documents before claiming retrieval quality.

## Embedding and vector-search status

The API initializes a Qdrant collection at startup. Registered document processing uses a lazy FastEmbed provider and writes generation-scoped dense vectors after MongoDB chunk persistence. Qdrant also stores a derived copy of each chunk's text in its payload and maintains a BM25 full-text index. Search runs dense semantic retrieval and BM25 lexical retrieval in parallel, then fuses their rankings with Reciprocal Rank Fusion (RRF). MongoDB remains authoritative for chunk text and provenance; every returned Qdrant hit is revalidated against MongoDB.

The initial model setting is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions). It is a baseline candidate, not yet validated as the final Arabic/English retrieval model. Its 128-token input limit is enforced before embedding through FastEmbed token counting. If a chunk exceeds the configured limit, processing fails rather than silently indexing truncated text; retry with a smaller `chunk_size`. The default is 256 characters with 32 characters of overlap to reduce the chance of exceeding the model's context window. See [the Stage 2.7 architecture decision](docs/architecture/embedding-and-vector-search.md).

Qdrant stores a derived `chunk_text` payload field for BM25 indexing; MongoDB remains the source of truth for returned text. If documents were indexed before BM25 was enabled, reprocess them so the new generation contains the text payload. Existing Qdrant points are not automatically deleted during this change.

Each processing run writes a new vector generation. The document registry's active generation is switched only after all vectors are stored; previous generations are then cleaned up best-effort. A failed run leaves the document in `failed` state and attempts to remove its incomplete vector generation. The hybrid search endpoint combines dense semantic retrieval with BM25 full-text ranking in Qdrant using RRF, then revalidates results against MongoDB. Optional answer generation uses the OpenAI Responses API with `store=false`, treats retrieved text as untrusted reference data, and validates citation labels against the retrieved sources. Reranking and evaluation on a representative labeled Arabic/English dataset remain outstanding.

## Technology

Python · FastAPI · Motor · MongoDB · Qdrant · FastEmbed · OpenAI Responses API · LangChain · PyMuPDF · Docker Compose

## License

See [LICENSE](LICENSE).
