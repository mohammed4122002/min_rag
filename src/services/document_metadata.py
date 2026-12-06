from pathlib import Path

from langchain_core.documents import Document


class DocumentMetadataEnricher:
    """Attach stable, privacy-conscious source tracking to each chunk."""

    METADATA_VERSION = 1

    def enrich(self, chunks: list[Document], file_id: str) -> list[Document]:
        if not file_id or Path(file_id).name != file_id:
            raise ValueError("file_id must be a plain filename")

        enriched_chunks = []
        for chunk in chunks:
            metadata = dict(chunk.metadata)

            raw_source = str(metadata.get("source") or file_id)
            source_name = Path(raw_source.replace("\\", "/")).name or file_id

            metadata.update(
                {
                    "metadata_version": self.METADATA_VERSION,
                    "source_file_id": file_id,
                    "source_name": source_name,
                    "file_type": Path(file_id).suffix.lower().lstrip("."),
                    # Avoid persisting machine-specific absolute file paths.
                    "source": source_name,
                }
            )

            page_index = metadata.get("page")
            if isinstance(page_index, int) and page_index >= 0:
                metadata["page_number"] = page_index + 1

            start_index = metadata.get("start_index")
            if isinstance(start_index, int) and start_index >= 0:
                metadata["char_start"] = start_index
                metadata["char_end"] = start_index + len(chunk.page_content)

            enriched_chunks.append(
                Document(page_content=chunk.page_content, metadata=metadata)
            )

        return enriched_chunks
