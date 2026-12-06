from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .BaseController import BaseController
from .ProjectController import ProjectController
from services.document_extractor import DocumentExtractor
from services.text_cleaner import TextCleaner


class ProcessController(BaseController):
    def __init__(self, project_id: str):
        super().__init__()
        self.project_id = project_id
        self.project_path = Path(ProjectController().get_project_path(project_id)).resolve()
        self.document_extractor = DocumentExtractor()
        self.text_cleaner = TextCleaner()

    def get_file_extension(self, file_id: str):
        return Path(file_id).suffix.lower()

    def _resolve_project_file(self, file_id: str) -> Path:
        candidate = (self.project_path / file_id).resolve()
        if candidate.parent != self.project_path or not candidate.is_file():
            raise FileNotFoundError("File does not exist in this project")
        return candidate

    def get_file_loader(self, file_id: str):
        candidate = self._resolve_project_file(file_id)
        return self.document_extractor.get_loader(candidate)

    def get_file_content(self, file_id: str):
        candidate = self._resolve_project_file(file_id)
        return self.document_extractor.extract(candidate)

    def process_file_content(
        self,
        file_content: list[Document],
        file_id: str,
        chunk_size: int = 512,
        overlap_size: int = 50,
    ) -> list[Document]:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if overlap_size < 0 or overlap_size >= chunk_size:
            raise ValueError("overlap_size must be smaller than chunk_size")

        # Clean extracted text before splitting so chunks contain normalized text.
        cleaned_documents = self.text_cleaner.clean_documents(file_content)
        if not cleaned_documents:
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len,
        )

        documents = text_splitter.split_documents(cleaned_documents)
        for document in documents:
            document.metadata["file_id"] = file_id
        return documents
