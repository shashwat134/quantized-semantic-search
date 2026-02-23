from pydantic import BaseModel, Field
from typing import Optional, Any, List
from enum import Enum


class IngestType(str, Enum):
    """Type of ingestion: single file or folder crawl."""
    file = "file"
    folder = "folder"


class FileType(str, Enum):
    """Supported file types for ingestion."""
    pdf = "pdf"
    docx = "docx"
    doc = "doc"
    pptx = "pptx"
    ppt = "ppt"
    csv = "csv"
    txt = "txt"
    md = "md"
    json = "json"
    html = "html"
    png = "png"
    jpg = "jpg"
    jpeg = "jpeg"
    webp = "webp"



class ApiResponse(BaseModel):
    """Standardized API response wrapper."""
    status_code: int
    message: str
    data: Optional[Any] = None


class DeleteRequest(BaseModel):
    """Request body for deleting ingested documents by file paths."""
    paths: List[str] = Field(..., description="List of file paths to delete")


class IngestionJobStatus(BaseModel):
    """Schema for job status tracking."""
    job_id: str
    status: str  # pending | processing | completed | failed | pending_crawl
    path: str
    type: str  # single_file | folder_crawl
    file_types: Optional[List[str]] = None
    total_files: Optional[int] = None
    processed_files: Optional[int] = None
    failed_files: Optional[int] = None
    error_message: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
