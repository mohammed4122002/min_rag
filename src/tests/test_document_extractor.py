from pathlib import Path

import pytest
from langchain_core.documents import Document

from services import document_extractor
from services.document_extractor import DocumentExtractionError, DocumentExtractor


def test_extracts_utf8_text_file(tmp_path: Path):
    source = tmp_path / "notes.txt"
    source.write_text("RAG extracts source documents.", encoding="utf-8")

    documents = DocumentExtractor().extract(source)

    assert len(documents) == 1
    assert documents[0].page_content == "RAG extracts source documents."
    assert documents[0].metadata["source"] == str(source)


def test_extracts_pdf_and_preserves_page_metadata(tmp_path: Path, monkeypatch):
    source = tmp_path / "report.pdf"
    source.write_bytes(b"%PDF-test")

    class FakePdfLoader:
        def __init__(self, file_path: str):
            self.file_path = file_path

        def load(self):
            return [
                Document(
                    page_content="First page",
                    metadata={"source": self.file_path, "page": 0},
                )
            ]

    monkeypatch.setattr(document_extractor, "PyMuPDFLoader", FakePdfLoader)

    documents = DocumentExtractor().extract(source)

    assert len(documents) == 1
    assert documents[0].page_content == "First page"
    assert documents[0].metadata["page"] == 0


def test_rejects_unsupported_extension(tmp_path: Path):
    source = tmp_path / "report.docx"
    source.write_text("not supported", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document extension"):
        DocumentExtractor().extract(source)


def test_rejects_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        DocumentExtractor().extract(tmp_path / "missing.txt")


def test_wraps_loader_errors_as_extraction_errors(tmp_path: Path, monkeypatch):
    source = tmp_path / "broken.txt"
    source.write_text("content", encoding="utf-8")

    class BrokenTextLoader:
        def __init__(self, file_path: str, encoding: str):
            pass

        def load(self):
            raise UnicodeError("invalid document encoding")

    monkeypatch.setattr(document_extractor, "TextLoader", BrokenTextLoader)

    with pytest.raises(DocumentExtractionError, match="Failed to extract content"):
        DocumentExtractor().extract(source)


def test_rejects_empty_extraction_result(tmp_path: Path, monkeypatch):
    source = tmp_path / "empty.txt"
    source.write_text("", encoding="utf-8")

    class EmptyTextLoader:
        def __init__(self, file_path: str, encoding: str):
            pass

        def load(self):
            return []

    monkeypatch.setattr(document_extractor, "TextLoader", EmptyTextLoader)

    with pytest.raises(DocumentExtractionError, match="No pages or text content"):
        DocumentExtractor().extract(source)
