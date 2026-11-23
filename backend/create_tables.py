"""
Safe database table initialization script for RepoMind.
Applies CREATE TABLE IF NOT EXISTS across all registered models.
Does not drop or delete existing data.
"""
from sqlalchemy import text
from app.core.config import settings
from app.db.session import engine, Base
from app.models import Repository, File, CodeChunk, Embedding


def create_all_tables():
    print(f"Connecting to database: {settings.POSTGRES_SERVER}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}...")
    with engine.connect() as conn:
        # Guarantee pgvector extension is enabled
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.commit()
        print("✓ Verified PostgreSQL 'vector' extension.")

    tables = [Repository.__tablename__, File.__tablename__, CodeChunk.__tablename__, Embedding.__tablename__]
    print(f"Creating tables: {tables}...")
    Base.metadata.create_all(bind=engine)
    print("✓ All tables created successfully without modifying existing data!")


if __name__ == "__main__":
    create_all_tables()
