import logging
from fastapi import APIRouter, HTTPException, Query

from Ingestion.schemas.schemas import ApiResponse
from Ingestion.database.mongo import mongodb

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/status/{job_id}")
async def get_job_status(job_id: str):
    """
    Get the current status of an ingestion job.
    Returns progress info including processed/total files for folder crawls.
    """
    status = await mongodb.get_job_status(job_id)

    if not status:
        raise HTTPException(404, detail=f"Job not found: {job_id}")

    return ApiResponse(
        status_code=200,
        message=f"Job status: {status.get('status', 'unknown')}",
        data=status,
    )


@router.get("/status")
async def list_recent_jobs(
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(20, ge=1, le=100, description="Number of records to return"),
):
    """List recent ingestion jobs, newest first."""
    cursor = mongodb.jobs.find(
        {}, {"_id": 0}
    ).sort("created_at", -1).skip(skip).limit(limit)

    jobs = await cursor.to_list(length=limit)

    return ApiResponse(
        status_code=200,
        message=f"Found {len(jobs)} jobs",
        data={
            "jobs": jobs,
            "pagination": {"skip": skip, "limit": limit, "returned": len(jobs)},
        },
    )
