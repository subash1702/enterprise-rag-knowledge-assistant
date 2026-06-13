from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.agents.graph import run_agent
from app.api.schemas import ChatRequest, ChatResponse, ReindexResponse, SourceContext, UploadResponse
from app.core.config import get_settings
from app.db.cache import RedisCache
from app.db.mongo import MongoLineageStore
from app.ingestion.index_documents import build_index
from app.ingestion.loaders import SUPPORTED_EXTENSIONS

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    cache = RedisCache()
    cached = await cache.get(request.question, request.metadata_filters)
    if cached:
        return ChatResponse(**cached, cached=True)

    result = await run_agent(request.question, request.metadata_filters)
    contexts = result.get("contexts", [])
    sources = [
        SourceContext(
            content=context.content,
            metadata=context.metadata,
            score=context.score,
            dense_score=context.dense_score,
            sparse_score=context.sparse_score,
        )
        for context in contexts
    ]
    response = ChatResponse(
        answer=result.get("answer", "No answer generated."),
        session_id=request.session_id,
        sources=sources,
        cached=False,
    )
    await MongoLineageStore().save_turn(
        session_id=request.session_id,
        question=request.question,
        answer=response.answer,
        contexts=[source.model_dump() for source in sources],
        metadata_filters=request.metadata_filters,
    )
    await cache.set(request.question, request.metadata_filters, response.model_dump())
    return response


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    department: str = Form(default="general"),
    document_type: str = Form(default="document"),
) -> UploadResponse:
    settings = get_settings()
    extension = Path(file.filename or "").suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {extension}")

    target_dir = settings.raw_docs_path / department / document_type
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / Path(file.filename or "uploaded_document").name
    content = await file.read()
    target_path.write_bytes(content)
    return UploadResponse(file_name=target_path.name, saved_path=str(target_path), message="Upload complete. Run /documents/reindex to include it.")


@router.post("/documents/reindex", response_model=ReindexResponse)
async def reindex_documents() -> ReindexResponse:
    try:
        result = build_index()
        return ReindexResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
