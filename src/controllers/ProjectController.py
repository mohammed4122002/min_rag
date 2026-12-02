import os

from .BaseController import BaseController


class ProjectController(BaseController):
    def __init__(self):
        super().__init__()

    def get_project_path(self, project_id: str):
        if not project_id.isalnum():
            raise ValueError("project_id must contain only letters and numbers")

        project_dir = os.path.realpath(os.path.join(self.base_dir, project_id))
        base_dir = os.path.realpath(self.base_dir)
        if os.path.commonpath([base_dir, project_dir]) != base_dir:
            raise ValueError("Invalid project path")

        os.makedirs(project_dir, exist_ok=True)
        return project_dir
