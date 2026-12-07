from langchain_core.documents import Document
import pytest

from services.document_chunker import DocumentChunker


def test_prefers_paragraph_boundaries_when_text_fits():
    chunker = DocumentChunker()
    documents = [
        Document(
            page_content="First paragraph.\n\nSecond paragraph.",
            metadata={"source": "guide.txt", "page": 0},
        )
    ]

    chunks = chunker.split(documents, chunk_size=24, overlap_size=0)

    assert [chunk.page_content for chunk in chunks] == [
        "First paragraph.",
        "Second paragraph.",
    ]


def test_preserves_arabic_sentence_punctuation():
    chunker = DocumentChunker()
    documents = [
        Document(page_content="هذه الجملة الأولى؟ هذه الجملة الثانية؟", metadata={"page": 1})
    ]

    chunks = chunker.split(documents, chunk_size=23, overlap_size=0)

    assert len(chunks) >= 2
    assert all(chunk.page_content.endswith("؟") for chunk in chunks[:-1])


def test_preserves_source_metadata_and_adds_chunk_positions():
    chunker = DocumentChunker()
    documents = [
        Document(
            page_content="A paragraph with enough words to create more than one chunk.",
            metadata={"source": "report.pdf", "page": 3, "file_id": "abc_report.pdf"},
        )
    ]

    chunks = chunker.split(documents, chunk_size=20, overlap_size=2)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "report.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 3 for chunk in chunks)
    assert all(chunk.metadata["file_id"] == "abc_report.pdf" for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["start_index"] >= 0 for chunk in chunks)


def test_keeps_page_documents_separate():
    chunker = DocumentChunker()
    documents = [
        Document(page_content="Page one content.", metadata={"page": 0}),
        Document(page_content="Page two content.", metadata={"page": 1}),
    ]

    chunks = chunker.split(documents, chunk_size=100, overlap_size=0)

    assert len(chunks) == 2
    assert [chunk.metadata["page"] for chunk in chunks] == [0, 1]


def test_validates_chunk_configuration():
    chunker = DocumentChunker()

    with pytest.raises(ValueError, match="chunk_size must be positive"):
        chunker.split([], chunk_size=0, overlap_size=0)

    with pytest.raises(ValueError, match="overlap_size"):
        chunker.split([], chunk_size=10, overlap_size=10)


def test_returns_empty_for_no_documents():
    assert DocumentChunker().split([]) == []


def test_default_chunk_configuration_is_aligned_with_embedding_baseline():
    assert DocumentChunker.DEFAULT_CHUNK_SIZE == 256
    assert DocumentChunker.DEFAULT_OVERLAP_SIZE == 32
