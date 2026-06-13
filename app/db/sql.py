from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

from app.core.config import get_settings

SAFE_TABLES = {"departments", "projects", "metrics"}


class SQLiteLookup:
    def __init__(self, sqlite_path: str | None = None) -> None:
        path = sqlite_path or get_settings().sqlite_path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}", future=True)

    def lookup(self, table: str, keyword: str, limit: int = 5) -> list[dict[str, Any]]:
        if table not in SAFE_TABLES:
            raise ValueError(f"Unsupported table: {table}")
        query = text(
            f"SELECT * FROM {table} "
            "WHERE LOWER(name) LIKE :term OR LOWER(description) LIKE :term "
            "LIMIT :limit"
        )
        with self.engine.connect() as connection:
            rows = connection.execute(query, {"term": f"%{keyword.lower()}%", "limit": limit}).mappings().all()
        return [dict(row) for row in rows]
