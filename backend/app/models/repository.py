from sqlalchemy import Column, DateTime, Integer, String, func
from sqlalchemy.orm import relationship
from app.db.session import Base


class Repository(Base):
    __tablename__ = "repositories"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(255), nullable=False, index=True)
    github_url = Column(String(512), unique=True, nullable=False, index=True)
    owner = Column(String(255), nullable=False, index=True)
    default_branch = Column(String(100), nullable=False, default="main")
    status = Column(String(50), nullable=False, default="pending", index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # Cascade deletion: deleting a repository deletes all its associated files
    files = relationship(
        "File",
        back_populates="repository",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Repository(id={self.id}, name='{self.name}', owner='{self.owner}', status='{self.status}')>"
