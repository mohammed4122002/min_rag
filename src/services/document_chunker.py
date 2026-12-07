from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    """Split documents on natural text boundaries while retaining provenance."""

    DEFAULT_CHUNK_SIZE = 256
    DEFAULT_OVERLAP_SIZE = 32

    SEPARATORS = [
        "\n\n",
        "\n",
        "؟",
        "!",
        "?",
        "؛",
        ";",
        "،",
        ",",
        "。",
        ".",
        " ",
        "",
    ]

    def split(
        self,
        documents: list[Document],
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap_size: int = DEFAULT_OVERLAP_SIZE,
    ) -> list[Document]:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if overlap_size < 0 or overlap_size >= chunk_size:
            raise ValueError("overlap_size must be non-negative and smaller than chunk_size")

        if not documents:
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len,
            separators=self.SEPARATORS,
            keep_separator="end",
            add_start_index=True,
        )

        chunks = splitter.split_documents(documents)

        # A stable zero-based sequence within this processing operation.
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = index

        return chunks
