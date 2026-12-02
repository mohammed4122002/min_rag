# Mini RAG API — FastAPI Document Upload and Text Chunking

A lightweight **FastAPI document-ingestion API** for Retrieval-Augmented Generation (RAG) workflows. Upload PDF and text files, organize them by project, and split their contents into text chunks with LangChain.

> **Project status:** This repository currently provides document upload and text chunking. It does not yet implement embeddings, vector storage, or semantic search.

## Features

- FastAPI REST API with interactive OpenAPI documentation.
- Project-based storage for uploaded documents.
- PDF and plain-text document loading.
- Configurable file validation, upload size, chunk size, and overlap.
- LangChain text splitting for RAG document preparation.

## API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/v1/` | Return the configured application name and version. |
| `POST` | `/api/v1/data/upload/{project_id}` | Validate and upload a document for a project. |
| `POST` | `/api/v1/data/process/{project_id}` | Load an uploaded document and split its text into chunks. |

Interactive API documentation is available at `http://127.0.0.1:8000/docs` when the server is running.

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
     "overlap_size": 50
   }
   ```

### Test with PowerShell

Replace the example file path with a file on your computer. The upload response contains the `file_id` needed by the process request.

```powershell
$upload = curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/data/upload/demo" -F "file=@C:\path\to\document.txt"
$uploadResult = $upload | ConvertFrom-Json
$uploadResult

$body = @{
    file_id = $uploadResult.file_id
    chunk_size = 512
    overlap_size = 50
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/data/process/demo" -Method Post -ContentType "application/json" -Body $body
```

## Getting started on Windows

Run these commands in PowerShell from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r src\requirements.txt
if (-not (Test-Path src\.env)) { Copy-Item src\.env.example src\.env }
Set-Location src
..\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

The server listens at `http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` to try the endpoints. Press `Ctrl+C` in the server terminal to stop it.

The application loads settings from `src\.env`. Keep API keys private and do not commit `.env`.

## Configuration

The application reads these settings from `.env`:

| Setting | Description |
| --- | --- |
| `APP_NAME` | Application name returned by the base endpoint. |
| `APP_VERSION` | Application version returned by the base endpoint. |
| `OPENAI_API_KEY` | Required configuration value for the application. |
| `FILE_ALLOWED_TYPES` | Allowed uploaded MIME types, such as `text/plain` and `application/pdf`. |
| `FILE_MAX_SIZE` | Maximum upload size in megabytes. |
| `FILE_DEFAULT_CHUNK_SIZE` | Number of bytes read per upload operation. |

See [`src/.env.example`](src/.env.example) for the local configuration template.

## Technology

Python · FastAPI · LangChain · PyMuPDF

## License

See [LICENSE](LICENSE).
