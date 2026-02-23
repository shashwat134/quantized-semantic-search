import os
import uuid
import shutil
from pathlib import Path
from Ingestion.config.settings import settings


def get_file_extension(filename: str) -> str:
    """Get lowercase file extension including the dot."""
    return Path(filename).suffix.lower()


def get_extractor_type(filename: str) -> str:
    """Map a filename to its extractor type based on extension."""
    ext = get_file_extension(filename)
    extractor_type = settings.SUPPORTED_EXTENSIONS.get(ext)
    if not extractor_type:
        raise ValueError(f"Unsupported file type: {ext}")
    return extractor_type


def is_supported_file(filename: str) -> bool:
    """Check if a file extension is supported."""
    ext = get_file_extension(filename)
    return ext in settings.SUPPORTED_EXTENSIONS


def save_temp_file(file_bytes: bytes, filename: str) -> str:
    """Save uploaded file bytes to a temp directory. Returns the file path."""
    os.makedirs(settings.TEMP_DIR, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    file_path = os.path.join(settings.TEMP_DIR, unique_name)
    with open(file_path, "wb") as f:
        f.write(file_bytes)
    return file_path


def cleanup_temp_file(file_path: str):
    """Remove a temp file if it exists."""
    if os.path.exists(file_path):
        os.remove(file_path)


def get_file_size_mb(file_path: str) -> float:
    """Get file size in MB."""
    return os.path.getsize(file_path) / (1024 * 1024)
