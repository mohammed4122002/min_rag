from pydantic import BaseModel, Field


class ProcessRequest(BaseModel):
    file_id: str = Field(..., min_length=1)
    chunk_size: int = Field(
        default=256,
        gt=0,
        description="Maximum chunk length in characters; keep it within the embedding model token limit.",
    )
    overlap_size: int = Field(default=32, ge=0, description="Chunk overlap in characters.")
    do_reset: bool = Field(
        default=True,
        description=(
            "Replace this file's existing chunks by default. Set false only "
            "to append an additional processing batch intentionally."
        ),
    )
