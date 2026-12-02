import os
import re
from pathlib import Path

from fastapi import UploadFile

from models import ResponseSignal
from .BaseController import BaseController
from .ProjectController import ProjectController


class DataController(BaseController):
    def __init__(self):
        super().__init__()
        self.size_scale = 1024 * 1024

    def validate_uploaded_file(self, file: UploadFile):
        allowed_types = {
            "application/pdf": ".pdf",
            "text/plain": ".txt",
        }
        expected_extension = allowed_types.get(file.content_type)
        if (
            expected_extension is None
            or Path(file.filename or "").suffix.lower() != expected_extension
            or file.content_type not in self.app_settings.FILE_ALLOWED_TYPES
        ):
            return False, ResponseSignal.FILE_TYPE_NOT_SUPPORTED.value

        max_bytes = self.app_settings.FILE_MAX_SIZE * self.size_scale
        if file.size is not None and file.size > max_bytes:
            return False, ResponseSignal.FILE_SIZE_EXCEEDED.value

        return True, ResponseSignal.FILE_VALIDATED_SUCCESS.value

    def generate_unique_filepath(self, orig_file_name: str, project_id: str):
        project_path = ProjectController().get_project_path(project_id=project_id)
        cleaned_file_name = self.get_clean_file_name(orig_file_name)
        random_key = self.generate_random_string()
        new_file_path = os.path.join(project_path, f"{random_key}_{cleaned_file_name}")

        while os.path.exists(new_file_path):
            random_key = self.generate_random_string()
            new_file_path = os.path.join(project_path, f"{random_key}_{cleaned_file_name}")

        return new_file_path, f"{random_key}_{cleaned_file_name}"

    @staticmethod
    def get_clean_file_name(orig_file_name: str):
        original_name = Path(orig_file_name).name
        cleaned_file_name = re.sub(r"[^\w.-]", "_", original_name).strip("._")
        if not cleaned_file_name:
            raise ValueError("Invalid filename")
        return cleaned_file_name
