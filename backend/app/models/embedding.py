from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector
from app.core.config import settings
from app.db.session import Base


class Embedding(Base):
    __tablename__ = "embeddings"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    chunk_id = Column(
        Integer,
        ForeignKey("code_chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    vector = Column(Vector(settings.EMBEDDING_DIMENSION), nullable=False)
    model_name = Column(
        String(100),
        nullable=False,
        default=settings.EMBEDDING_MODEL_NAME,
        index=True,
    )
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint("chunk_id", "model_name", name="uq_chunk_model"),
    )

    # Relationships
    chunk = relationship("CodeChunk", back_populates="embeddings")

    def __repr__(self) -> str:
        return (
            f"<Embedding(id={self.id}, chunk_id={self.chunk_id}, "
            f"model='{self.model_name}', dim={settings.EMBEDDING_DIMENSION})>"
        )
