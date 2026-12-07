from pydantic import BaseModel, Field


class ProjectCreateRequest(BaseModel):
    project_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern="^[A-Za-z0-9]+$",
    )
