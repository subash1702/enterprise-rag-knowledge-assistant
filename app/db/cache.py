from __future__ import annotations

import hashlib
import json
from typing import Any

import redis.asyncio as redis

from app.core.config import get_settings


class RedisCache:
    def __init__(self) -> None:
        self.client = redis.from_url(get_settings().redis_url, decode_responses=True)

    @staticmethod
    def make_key(question: str, filters: dict[str, Any] | None) -> str:
        raw = json.dumps({"question": question, "filters": filters or {}}, sort_keys=True)
        return "rag:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def get(self, question: str, filters: dict[str, Any] | None) -> dict[str, Any] | None:
        try:
            value = await self.client.get(self.make_key(question, filters))
            return json.loads(value) if value else None
        except Exception:
            return None

    async def set(self, question: str, filters: dict[str, Any] | None, payload: dict[str, Any], ttl_seconds: int = 900) -> None:
        try:
            await self.client.setex(self.make_key(question, filters), ttl_seconds, json.dumps(payload))
        except Exception:
            return
