import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central configuration for the Ingestion pipeline."""

    # Database
    MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "quantized_search")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "documents")
    JOBS_COLLECTION: str = os.getenv("JOBS_COLLECTION", "ingestion_jobs")

    # Data folder (root for file/folder ingestion)
    DATA_FOLDER_PATH: str = os.getenv("DATA_FOLDER_PATH", "./data")

    # Embedding
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "mixedbread-ai/mxbai-embed-large-v1")
    EMBEDDING_DIMENSION: int = 1024

    # Chunking
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # File handling
    TEMP_DIR: str = os.getenv("TEMP_DIR", "tmp/uploads")
    MAX_FILE_SIZE_MB: int = 100

    # Extension → extractor type mapping
    SUPPORTED_EXTENSIONS: dict = {
        ".pdf": "pdf",
        ".docx": "docx",
        ".doc": "docx",
        ".pptx": "pptx",
        ".ppt": "pptx",
        ".csv": "text",
        ".txt": "text",
        ".md": "text",
        ".json": "text",
        ".html": "text",
        ".htm": "text",
        ".png": "image",
        ".jpg": "image",
        ".jpeg": "image",
        ".webp": "image",
        ".bmp": "image",
        ".tiff": "image",
    }


    class Config:
        env_file = ".env"
        extra = "allow"


settings = Settings()
