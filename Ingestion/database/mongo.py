import logging
from datetime import datetime, timezone
from motor.motor_asyncio import AsyncIOMotorClient
from Ingestion.config.settings import settings

logger = logging.getLogger(__name__)


class MongoDB:
    """
    Async MongoDB client using motor.
    Provides helpers for job tracking, document storage, find, and delete.
    """

    def __init__(self):
        self._client: AsyncIOMotorClient = None

    def connect(self):
        """Initialize the motor client."""
        if self._client is None:
            self._client = AsyncIOMotorClient(settings.MONGODB_URI)
            logger.info(f"Connected to MongoDB: {settings.MONGODB_URI}")

    def close(self):
        """Close the motor client."""
        if self._client:
            self._client.close()
            self._client = None
            logger.info("MongoDB connection closed")

    @property
    def db(self):
        if self._client is None:
            self.connect()
        return self._client[settings.DATABASE_NAME]

    @property
    def documents(self):
        """Documents collection (chunks + embeddings)."""
        return self.db[settings.COLLECTION_NAME]

    @property
    def jobs(self):
        """Ingestion jobs collection (status tracking)."""
        return self.db[settings.JOBS_COLLECTION]

    # ── Job Status ──────────────────────────────────────────────

    async def upsert_job_status(self, job_id: str, data: dict):
        """Create or update a job status record."""
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        await self.jobs.update_one(
            {"job_id": job_id},
            {"$set": data},
            upsert=True,
        )

    async def get_job_status(self, job_id: str) -> dict | None:
        """Get the status of an ingestion job."""
        return await self.jobs.find_one({"job_id": job_id}, {"_id": 0})

    # ── Document Storage ────────────────────────────────────────

    async def store_document(self, doc_record: dict):
        """Store an ingested document with its chunks."""
        await self.documents.insert_one(doc_record)

    # ── Find ────────────────────────────────────────────────────

    async def find_file_locations(
        self, type: str, name: str, skip: int = 0, limit: int = 20
    ) -> list[dict]:
        """
        Find ingested files/folders by name.
        - type='file': exact filename match
        - type='folder': folder path contains name
        """
        if type == "file":
            query = {"filename": name}
        else:
            query = {"path": {"$regex": name, "$options": "i"}}

        cursor = self.documents.find(
            query, {"_id": 0, "chunks": 0}
        ).skip(skip).limit(limit)

        return await cursor.to_list(length=limit)

    # ── Delete ──────────────────────────────────────────────────

    async def delete_by_paths(self, paths: list[str]) -> int:
        """Delete documents matching any of the given file paths."""
        result = await self.documents.delete_many({"path": {"$in": paths}})
        return result.deleted_count


# Singleton instance
mongodb = MongoDB()
