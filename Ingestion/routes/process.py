import uuid
import os
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List
from fastapi import APIRouter, HTTPException, BackgroundTasks, Query

from Ingestion.config.settings import settings
from Ingestion.schemas.schemas import ApiResponse, DeleteRequest, IngestType, FileType
from Ingestion.services.Ingestion_services import ingest_single_file, crawl_and_ingest
from Ingestion.database.mongo import mongodb

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/ingest")
async def ingest_endpoint(
    background_tasks: BackgroundTasks,
    type: IngestType = Query(..., description="file or folder"),
    path: str = Query(..., description="Path to the file or folder"),
    file_types: List[FileType] = Query(
        ...,
        description=(
            "**Select file types to ingest.**\n\n"
            "* **UI:** Hold `Ctrl` (Windows) or `Cmd` (Mac) + click to select multiple.\n"
            "* **cURL:** Repeat the parameter: `&file_types=ppt&file_types=pdf`"
        ),
    ),
):
    """
    Ingest a file or recursively ingest a folder.
    Returns a Job ID immediately for tracking.
    """
    base_path = Path(settings.DATA_FOLDER_PATH).resolve()

    # Strip leading slashes to prevent "absolute path" override
    clean_req_path = path.lstrip("/").lstrip("\\")
    target_path = (base_path / clean_req_path).resolve()

    # Security: Ensure we didn't escape the data folder
    if not str(target_path).startswith(str(base_path)):
        raise HTTPException(
            403, detail="Access denied: Path is outside the allowed data directory."
        )

    abs_path = str(target_path)

    if not os.path.exists(abs_path):
        raise HTTPException(
            404,
            detail=f"Path not found: {clean_req_path} (Looked in {base_path})",
        )

    # Generate Main Job ID
    job_id = str(uuid.uuid4())

    file_types_str = [ft.value for ft in file_types]

    response_data = {
        "job_id": job_id,
        "path": abs_path,
        "type": type,
        "requested_file_types": file_types_str,
    }

    if type == "file":
        if not os.path.isfile(abs_path):
            raise HTTPException(400, detail="Type is 'file' but path is not a file")

        # Initialize Status
        await mongodb.upsert_job_status(
            job_id,
            {
                "status": "pending",
                "path": abs_path,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "type": "single_file",
            },
        )

        # Start Task
        background_tasks.add_task(
            ingest_single_file, abs_path, job_id, file_types=file_types_str
        )
        msg = "File ingestion started"

    elif type == "folder":
        if not os.path.isdir(abs_path):
            raise HTTPException(400, detail="Type is 'folder' but path is not a directory")

        # Initialize Status
        await mongodb.upsert_job_status(
            job_id,
            {
                "status": "pending_crawl",
                "path": abs_path,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "type": "folder_crawl",
                "file_types": file_types_str,
            },
        )

        # Start Task
        background_tasks.add_task(
            crawl_and_ingest, abs_path, job_id, file_types=file_types_str
        )
        msg = "Folder crawl and ingestion started"

    return ApiResponse(status_code=202, message=msg, data=response_data)


@router.post("/find")
async def find_endpoint(
    type: IngestType = Query(..., description="file or folder"),
    name: str = Query(..., description="Filename (exact) or folder name (contains)"),
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(20, ge=1, le=100, description="Number of records to return"),
):
    """Find ingested files or folders by name."""
    results = await mongodb.find_file_locations(type, name, skip, limit)
    return ApiResponse(
        status_code=200,
        message=f"Found {len(results)} matches",
        data={
            "results": results,
            "pagination": {"skip": skip, "limit": limit, "returned": len(results)},
        },
    )


@router.delete("/delete")
async def delete_endpoint(req: DeleteRequest):
    """Delete ingested documents by file paths."""
    normalized_paths = [str(Path(p).resolve()) for p in req.paths]
    deleted_count = await mongodb.delete_by_paths(normalized_paths)

    if deleted_count == 0:
        return ApiResponse(
            status_code=404, message="No records found to delete", data={"deleted": 0}
        )

    return ApiResponse(
        status_code=200,
        message="Deletion successful",
        data={"deleted_count": deleted_count},
    )
