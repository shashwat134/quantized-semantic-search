from dataclasses import dataclass, field
from typing import Optional, Any
from datetime import datetime


@dataclass
class Chunk:
    """A single chunk of extracted text with its embedding."""
    text: str
    chunk_index: int
    source_page: Optional[int] = None
    embedding: Optional[list[float]] = None
    embedding_binary: Optional[bytes] = None
    embedding_int8: Optional[list[int]] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Document:
    """Represents a fully ingested document."""
    filename: str
    file_type: str
    chunks: list[Chunk] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    status: str = "pending"  # pending | processing | completed | failed
    error_message: Optional[str] = None
    document_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "status": self.status,
            "error_message": self.error_message,
            "chunk_count": len(self.chunks),
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }
