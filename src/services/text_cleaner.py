import unicodedata
import re

from langchain_core.documents import Document


class TextCleaner:
    """Normalize extracted text without changing its linguistic meaning."""

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("Document text must be a string")

        # Canonical Unicode normalization keeps equivalent text consistent.
        text = unicodedata.normalize("NFC", text)

        # Normalize line endings and common non-breaking spaces.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\u00a0", " ").replace("\u202f", " ")
        text = text.replace("\t", " ")

        # Remove control characters, but preserve line breaks.
        text = "".join(
            character
            for character in text
            if character == "\n" or unicodedata.category(character) != "Cc"
        )

        # Collapse horizontal whitespace while preserving paragraph boundaries.
        lines = [" ".join(line.split()) for line in text.split("\n")]
        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def clean_documents(self, documents: list[Document]) -> list[Document]:
        """Return cleaned Documents while preserving each document's metadata."""
        cleaned_documents = []

        for document in documents:
            cleaned_text = self.clean_text(document.page_content)
            if not cleaned_text:
                continue

            cleaned_documents.append(
                Document(
                    page_content=cleaned_text,
                    metadata=dict(document.metadata),
                )
            )

        return cleaned_documents
