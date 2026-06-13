from pathlib import Path
from sqlalchemy import create_engine, text

from app.core.config import get_settings


def seed() -> None:
    settings = get_settings()
    Path(settings.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{settings.sqlite_path}", future=True)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS departments"))
        connection.execute(text("DROP TABLE IF EXISTS projects"))
        connection.execute(text("DROP TABLE IF EXISTS metrics"))
        connection.execute(text("CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT, description TEXT, owner TEXT)"))
        connection.execute(text("CREATE TABLE projects (id INTEGER PRIMARY KEY, name TEXT, description TEXT, owner TEXT, status TEXT)"))
        connection.execute(text("CREATE TABLE metrics (id INTEGER PRIMARY KEY, name TEXT, description TEXT, value REAL, period TEXT)"))
        connection.execute(
            text("INSERT INTO departments (name, description, owner) VALUES (:name, :description, :owner)"),
            [
                {"name": "AI Platform", "description": "Owns RAG infrastructure, model governance, and retrieval evaluation.", "owner": "Priya Shah"},
                {"name": "Data Engineering", "description": "Owns ingestion pipelines, warehouse models, and quality checks.", "owner": "Marcus Lee"},
            ],
        )
        connection.execute(
            text("INSERT INTO projects (name, description, owner, status) VALUES (:name, :description, :owner, :status)"),
            [
                {"name": "Enterprise RAG", "description": "Hybrid retrieval assistant for internal policies and strategy documents.", "owner": "AI Platform", "status": "Production pilot"},
                {"name": "Latency Reduction", "description": "Redis caching and async API work to reduce p95 latency.", "owner": "Data Engineering", "status": "Active"},
            ],
        )
        connection.execute(
            text("INSERT INTO metrics (name, description, value, period) VALUES (:name, :description, :value, :period)"),
            [
                {"name": "Q&A Accuracy", "description": "Manual evaluation accuracy across enterprise questions.", "value": 87.0, "period": "pilot"},
                {"name": "Context Recall Lift", "description": "Ragas context recall lift over dense-only retrieval.", "value": 14.0, "period": "pilot"},
                {"name": "p95 Latency", "description": "Cached async FastAPI p95 latency in seconds.", "value": 2.0, "period": "pilot"},
            ],
        )
    print(f"Seeded {settings.sqlite_path}")


if __name__ == "__main__":
    seed()
