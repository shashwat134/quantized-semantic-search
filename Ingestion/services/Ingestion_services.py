import os
import uuid
import logging
from pathlib import Path
from datetime import datetime, timezone

from Ingestion.config.settings import settings
from Ingestion.database.mongo import mongodb
from Ingestion.services.chunking_service import ChunkingService
from Ingestion.services.embedding_service import EmbeddingService
from Ingestion.utils.file_utils import get_extractor_type, get_file_extension

from Ingestion.tools.pdf_extractor import PDFExtractor
from Ingestion.tools.docx_extractor import DocxExtractor
from Ingestion.tools.pptx_extractor import PptxExtractor
from Ingestion.tools.image_extractor import ImageExtractor
from Ingestion.tools.text_extractor import TextExtractor


logger = logging.getLogger(__name__)

EXTRACTOR_MAP = {
    "pdf": PDFExtractor,
    "docx": DocxExtractor,
    "pptx": PptxExtractor,
    "image": ImageExtractor,
    "text": TextExtractor,
}


chunking_service = ChunkingService()
embedding_service = EmbeddingService()


def _file_matches_types(filename: str, file_types: list[str]) -> bool:
    """Check if a file's extension matches the requested file types."""
    ext = get_file_extension(filename).lstrip(".")
    return ext in file_types


def _get_extractor(file_path: str):
    """Get the appropriate extractor for a file."""
    extractor_type = get_extractor_type(os.path.basename(file_path))
    cls = EXTRACTOR_MAP.get(extractor_type)
    if not cls:
        raise ValueError(f"No extractor for type: {extractor_type}")
    return cls()


async def _process_file(file_path: str) -> dict:
    """
    Core processing for a single file:
    extract → chunk → embed → return document record.
    """
    filename = os.path.basename(file_path)
    extractor_type = get_extractor_type(filename)

    # 1. Extract
    extractor = _get_extractor(file_path)
    extracted = extractor.extract(file_path)

    if not extracted:
        return {
            "filename": filename,
            "path": file_path,
            "file_type": extractor_type,
            "status": "completed",
            "chunk_count": 0,
            "chunks": [],
            "message": "No text extracted",
        }

    # 2. Chunk
    chunked = chunking_service.chunk_extracted(extracted)

    # 3. Embed
    texts = [c["text"] for c in chunked]
    embeddings = embedding_service.embed_and_quantize(texts)

    # 4. Build chunk records
    chunks = []
    for i, chunk_data in enumerate(chunked):
        chunks.append({
            "text": chunk_data["text"],
            "chunk_index": i,
            "source_page": chunk_data["metadata"].get("page"),
            "embedding_int8": embeddings["int8"][i].tolist(),
            "metadata": chunk_data["metadata"],
        })

    return {
        "filename": filename,
        "path": str(Path(file_path).resolve()),
        "file_type": extractor_type,
        "status": "completed",
        "chunk_count": len(chunks),
        "chunks": chunks,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


async def ingest_single_file(
    file_path: str, job_id: str, file_types: list[str] = None
):
    """
    Ingest a single file (run as a background task).
    Updates job status in MongoDB throughout.
    """
    try:
        # Update status → processing
        await mongodb.upsert_job_status(job_id, {"status": "processing"})

        filename = os.path.basename(file_path)

        # Check if file type is in requested types
        if file_types:
            if not _file_matches_types(filename, file_types):
                await mongodb.upsert_job_status(
                    job_id,
                    {
                        "status": "failed",
                        "error_message": f"File type not in requested types: {file_types}",
                    },
                )
                return

        # Process
        doc_record = await _process_file(file_path)
        doc_record["job_id"] = job_id

        # Store in documents collection
        await mongodb.store_document(doc_record)

        # Update job status → completed
        await mongodb.upsert_job_status(
            job_id,
            {
                "status": "completed",
                "chunk_count": doc_record["chunk_count"],
                "filename": filename,
            },
        )
        logger.info(f"[{job_id}] Ingested {filename} → {doc_record['chunk_count']} chunks")

    except Exception as e:
        logger.error(f"[{job_id}] Ingestion failed: {e}")
        await mongodb.upsert_job_status(
            job_id, {"status": "failed", "error_message": str(e)}
        )


async def crawl_and_ingest(
    folder_path: str, job_id: str, file_types: list[str] = None
):
    """
    Recursively crawl a folder and ingest all matching files (run as a background task).
    Updates job status with progress throughout.
    """
    try:
        # Discover files
        all_files = []
        for root, _dirs, files in os.walk(folder_path):
            for f in files:
                full_path = os.path.join(root, f)
                # Filter by requested file types
                if file_types and not _file_matches_types(f, file_types):
                    continue
                # Filter by supported extensions
                ext = get_file_extension(f)
                if ext in settings.SUPPORTED_EXTENSIONS:
                    all_files.append(full_path)

        total = len(all_files)
        await mongodb.upsert_job_status(
            job_id,
            {
                "status": "processing",
                "total_files": total,
                "processed_files": 0,
                "failed_files": 0,
            },
        )

        logger.info(f"[{job_id}] Found {total} files to ingest in {folder_path}")

        processed = 0
        failed = 0

        for file_path in all_files:
            try:
                doc_record = await _process_file(file_path)
                doc_record["job_id"] = job_id
                await mongodb.store_document(doc_record)
                processed += 1
            except Exception as e:
                logger.error(f"[{job_id}] Failed to process {file_path}: {e}")
                failed += 1

            # Update progress every file
            await mongodb.upsert_job_status(
                job_id,
                {
                    "processed_files": processed,
                    "failed_files": failed,
                },
            )

        # Final status
        final_status = "completed" if failed == 0 else "completed_with_errors"
        await mongodb.upsert_job_status(
            job_id,
            {
                "status": final_status,
                "total_files": total,
                "processed_files": processed,
                "failed_files": failed,
            },
        )
        logger.info(
            f"[{job_id}] Crawl complete: {processed}/{total} files, {failed} failed"
        )

    except Exception as e:
        logger.error(f"[{job_id}] Crawl failed: {e}")
        await mongodb.upsert_job_status(
            job_id, {"status": "failed", "error_message": str(e)}
        )
