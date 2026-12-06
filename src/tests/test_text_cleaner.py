from langchain_core.documents import Document

from services.text_cleaner import TextCleaner


def test_normalizes_unicode_and_line_endings():
    cleaner = TextCleaner()

    result = cleaner.clean_text("Cafe\u0301\r\nSecond line\rThird line")

    assert result == "Café\nSecond line\nThird line"


def test_collapses_whitespace_but_preserves_paragraphs():
    cleaner = TextCleaner()

    result = cleaner.clean_text("  First   line  \n\n\n  Second\u00a0paragraph  ")

    assert result == "First line\n\nSecond paragraph"


def test_removes_control_characters_without_removing_newlines():
    cleaner = TextCleaner()

    result = cleaner.clean_text("alpha\x00beta\x07\ngamma")

    assert result == "alphabeta\ngamma"


def test_preserves_arabic_diacritics_tatweel_and_joiners():
    cleaner = TextCleaner()
    arabic_text = "مُحَمَّد ـ لا‍"

    assert cleaner.clean_text(arabic_text) == arabic_text


def test_clean_documents_preserves_metadata_and_does_not_mutate_input():
    cleaner = TextCleaner()
    source = Document(
        page_content="  Page   content  ",
        metadata={"source": "report.pdf", "page": 2},
    )

    result = cleaner.clean_documents([source])

    assert len(result) == 1
    assert result[0].page_content == "Page content"
    assert result[0].metadata == {"source": "report.pdf", "page": 2}
    assert source.page_content == "  Page   content  "
    assert result[0] is not source


def test_clean_documents_skips_empty_documents():
    cleaner = TextCleaner()
    documents = [
        Document(page_content=" \n\x00 ", metadata={"page": 0}),
        Document(page_content="Useful text", metadata={"page": 1}),
    ]

    result = cleaner.clean_documents(documents)

    assert len(result) == 1
    assert result[0].page_content == "Useful text"
    assert result[0].metadata["page"] == 1
