from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient

from app.core.config import get_settings


class MongoLineageStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.client = AsyncIOMotorClient(settings.mongodb_uri, serverSelectionTimeoutMS=1200)
        self.db = self.client[settings.mongodb_db]
        self.collection = self.db["conversation_lineage"]

    async def save_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        contexts: list[dict[str, Any]],
        metadata_filters: dict[str, Any] | None,
    ) -> None:
        payload = {
            "session_id": session_id,
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "metadata_filters": metadata_filters or {},
            "created_at": datetime.now(timezone.utc),
        }
        try:
            await self.collection.insert_one(payload)
        except Exception:
            return

    async def history(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        try:
            cursor = self.collection.find({"session_id": session_id}).sort("created_at", -1).limit(limit)
            return await cursor.to_list(length=limit)
        except Exception:
            return []
