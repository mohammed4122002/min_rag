# Mini RAG API — FastAPI Document Upload and Text Chunking

A lightweight **FastAPI document-ingestion API** for Retrieval-Augmented Generation (RAG) workflows. Upload PDF and text files, organize them by project, extract their text, split it into chunks, and store project/chunk records in MongoDB.

> **Project status:** This repository currently implements document ingestion and chunk storage. Embeddings, vector search, retrieval, and LLM answer generation are not implemented yet.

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

## Requirements

- Python 3.10+
- Docker Desktop (for local MongoDB)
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

### 3. Start MongoDB

```powershell
docker compose -f docker/docker-compose.yml up -d
```

The database is exposed locally at port `27007` and its data is persisted in the `mongodata` Docker volume.

### 4. Start the API

```powershell
Set-Location src
..\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

The server listens at `http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` to try the endpoints. Press `Ctrl+C` in the server terminal to stop it.

To stop MongoDB while preserving its data:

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
| `OPENAI_API_KEY` | Reserved for the later LLM/embedding integration; currently required by settings. |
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
| `POST` | `/api/v1/data/process/{project_id}` | Extract, clean, split, and store a document's chunks. |
| `GET` | `/api/v1/data/list/{project_id}` | List registered documents for a project with pagination and lifecycle metadata. |
| `DELETE` | `/api/v1/data/{project_id}/{file_id}` | Delete one registered document, its project-scoped chunks, and its stored file. |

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
     "chunk_size": 512,
     "overlap_size": 50,
     "do_reset": true
   }
   ```

When `do_reset` is `true`, the API replaces only the chunks belonging to the specified file inside the specified project. It does not intentionally delete chunks belonging to other files in that project. The replacement first stores the new chunks under a temporary batch marker, then removes the previous chunks for that file. If inserting the new chunks fails, the staged chunks are cleaned up and the previous chunks are retained.

This is a staged replacement, not a MongoDB multi-document transaction. A process or machine crash between staging and cleanup can leave both old and new generations. Also, MongoDB `delete_many` is not atomic across all matching documents, so an error during the deletion step can leave the previous generation partially deleted. Concurrent reprocessing of the same file is not yet serialized. For strict production guarantees, the next design step should use a replica-set transaction or an explicit active-generation pointer, plus a per-file processing lock.

Registered documents move through `uploaded`, `processing`, `processed`, and `failed` states; `deleting` is used while a delete operation is active. A document cannot be claimed for deletion while it is processing, and a second processing request is rejected while processing or deleting is active. Documents uploaded before the registry was introduced remain processable, but they do not appear in the registry listing and cannot use the registry-backed delete endpoint.

Deletion is deliberately scoped by both project and file ID. It removes the matching chunks, then the stored file, and finally the registry record. These operations span MongoDB and the local filesystem and are not a single transaction. If a step fails, the registry record is retained with a failure status so the operation can be investigated and retried; already completed deletion steps are designed to be repeatable.

When `do_reset` is `false`, processing appends chunks and repeated requests can create duplicates. Registered-document processing requests are serialized by a conditional lifecycle claim, but appending is still an explicit opt-in behavior.

## Test with PowerShell

Replace the example file path with a file on your computer.

```powershell
$upload = curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/data/upload/demo" -F "file=@C:\path\to\document.txt"
$uploadResult = $upload | ConvertFrom-Json
$uploadResult

$body = @{
    file_id = $uploadResult.file_id
    chunk_size = 512
    overlap_size = 50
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

## Technology

Python · FastAPI · Motor · MongoDB · LangChain · PyMuPDF · Docker Compose

## License

See [LICENSE](LICENSE).
