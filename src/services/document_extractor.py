from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader


class DocumentExtractionError(RuntimeError):
    """Raised when a supported document cannot be extracted."""


class DocumentExtractor:
    """Load supported local documents into LangChain Document objects."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

    def get_loader(self, file_path: Path):
        path = Path(file_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(f"Document does not exist: {path}")

        extension = path.suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported document extension: {extension or 'none'}")

        if extension == ".pdf":
            return PyMuPDFLoader(str(path))

        return TextLoader(str(path), encoding="utf-8")

    def extract(self, file_path: Path):
        path = Path(file_path).resolve()
        loader = self.get_loader(path)

        try:
            documents = loader.load()
        except Exception as exc:
            raise DocumentExtractionError(
                f"Failed to extract content from '{path.name}'"
            ) from exc

        if not documents:
            raise DocumentExtractionError(
                f"No pages or text content were extracted from '{path.name}'"
            )

        return documents
