from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .BaseController import BaseController
from .ProjectController import ProjectController
from models import ProcessingEnum


class ProcessController(BaseController):
    def __init__(self, project_id: str):
        super().__init__()
        self.project_id = project_id
        self.project_path = Path(ProjectController().get_project_path(project_id)).resolve()

    def get_file_extension(self, file_id: str):
        return Path(file_id).suffix.lower()

    def get_file_loader(self, file_id: str):
        candidate = (self.project_path / file_id).resolve()
        if candidate.parent != self.project_path or not candidate.is_file():
            raise FileNotFoundError("File does not exist in this project")

        extension = self.get_file_extension(file_id)
        if extension == ProcessingEnum.TXT.value:
            return TextLoader(str(candidate), encoding="utf-8")
        if extension == ProcessingEnum.PDF.value:
            return PyMuPDFLoader(str(candidate))
        raise ValueError("Unsupported file extension")

    def get_file_content(self, file_id: str):
        loader = self.get_file_loader(file_id=file_id)
        return loader.load()

    def process_file_content(
        self,
        file_content: list,
        file_id: str,
        chunk_size: int = 512,
        overlap_size: int = 50,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if overlap_size < 0 or overlap_size >= chunk_size:
            raise ValueError("overlap_size must be smaller than chunk_size")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len,
        )

        documents = text_splitter.split_documents(file_content)
        for document in documents:
            document.metadata["file_id"] = file_id
        return documents
