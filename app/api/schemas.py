from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3)
    session_id: str = Field(default="default-session")
    metadata_filters: dict[str, Any] = Field(default_factory=dict)


class SourceContext(BaseModel):
    content: str
    metadata: dict[str, Any]
    score: float
    dense_score: float
    sparse_score: float


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[SourceContext]
    cached: bool = False


class UploadResponse(BaseModel):
    file_name: str
    saved_path: str
    message: str


class ReindexResponse(BaseModel):
    documents: int
    chunks: int
