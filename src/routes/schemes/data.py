from pydantic import BaseModel, Field


class ProcessRequest(BaseModel):
    file_id: str = Field(..., min_length=1)
    chunk_size: int = Field(default=512, gt=0)
    overlap_size: int = Field(default=50, ge=0)
    do_reset: bool = Field(
        default=True,
        description=(
            "Replace this file's existing chunks by default. Set false only "
            "to append an additional processing batch intentionally."
        ),
    )
