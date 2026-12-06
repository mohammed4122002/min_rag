from langchain_core.documents import Document
import pytest

from services.document_metadata import DocumentMetadataEnricher


def test_adds_stable_source_and_file_metadata():
    chunks = [
        Document(
            page_content="Evidence from page one",
            metadata={"source": "/tmp/uploads/random_report.pdf", "page": 0,
                      "start_index": 12, "chunk_index": 0},
        )
    ]

    enriched = DocumentMetadataEnricher().enrich(chunks, "abc_report.pdf")

    metadata = enriched[0].metadata
    assert metadata["metadata_version"] == 1
    assert metadata["source_file_id"] == "abc_report.pdf"
    assert metadata["source_name"] == "random_report.pdf"
    assert metadata["source"] == "random_report.pdf"
    assert metadata["file_type"] == "pdf"
    assert metadata["page"] == 0
    assert metadata["page_number"] == 1
    assert metadata["char_start"] == 12
    assert metadata["char_end"] == 12 + len("Evidence from page one")
    assert metadata["chunk_index"] == 0


def test_supports_text_files_without_page_metadata():
    chunk = Document(page_content="Plain text", metadata={"start_index": 0})

    enriched = DocumentMetadataEnricher().enrich([chunk], "notes.txt")

    metadata = enriched[0].metadata
    assert metadata["source_name"] == "notes.txt"
    assert metadata["file_type"] == "txt"
    assert "page_number" not in metadata
    assert metadata["char_start"] == 0
    assert metadata["char_end"] == len("Plain text")


def test_does_not_mutate_original_chunk_metadata():
    original = Document(page_content="Text", metadata={"source": "/tmp/a.txt"})
    original_metadata = dict(original.metadata)

    DocumentMetadataEnricher().enrich([original], "a.txt")

    assert original.metadata == original_metadata


@pytest.mark.parametrize("file_id", ["", "../secret.pdf", "folder/file.pdf"])
def test_rejects_non_filename_file_ids(file_id):
    with pytest.raises(ValueError, match="plain filename"):
        DocumentMetadataEnricher().enrich([], file_id)


def test_returns_empty_for_no_chunks():
    assert DocumentMetadataEnricher().enrich([], "empty.txt") == []
