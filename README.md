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

### Upload a document

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/data/upload/demo-project" \
  -F "file=@document.pdf"
```

The successful response includes a `file_id`. Use that value to process the uploaded document:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/data/process/demo-project" \
  -H "Content-Type: application/json" \
  -d "{\"file_id\":\"FILE_ID_FROM_UPLOAD\",\"chunk_size\":512,\"overlap_size\":50}"
```

## Getting started

Run these commands from the `src` directory:

```bash
python -m venv .venv
```

Activate the virtual environment, then install the dependencies and create a local environment file:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set the required values in `.env`. Keep API keys private and do not commit `.env`.

Start the development server from `src`:

```bash
uvicorn main:app --reload
```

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
