from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import relationship
from app.db.session import Base


class File(Base):
    __tablename__ = "files"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    file_path = Column(String(1024), nullable=False, index=True)
    language = Column(String(50), nullable=True, index=True)
    file_size = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint("repository_id", "file_path", name="uq_repository_file_path"),
    )

    # Relationships
    repository = relationship("Repository", back_populates="files")
    # Cascade deletion: deleting a file deletes all its code chunks
    chunks = relationship(
        "CodeChunk",
        back_populates="file",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<File(id={self.id}, repository_id={self.repository_id}, "
            f"file_path='{self.file_path}', language='{self.language}')>"
        )
