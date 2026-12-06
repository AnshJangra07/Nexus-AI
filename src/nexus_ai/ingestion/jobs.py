"""A durable job queue in the primary database.

Jobs are enqueued in the same transaction as the document version (no dual write),
claimed with SKIP LOCKED plus a conditional update, retried with exponential backoff
and moved to a dead-letter state when attempts are exhausted.
"""

from datetime import timedelta

from sqlalchemy import and_, or_, select, update

from nexus_ai.db.models import DocumentVersion, IngestionJob, utcnow
from nexus_ai.db.session import Database
from nexus_ai.observability.metrics import INGESTION_JOBS, INGESTION_QUEUE_WAIT


class JobQueue:
    def __init__(self, db: Database, backoff_seconds: float, lock_timeout: int):
        self.db = db
        self.backoff_seconds = backoff_seconds
        self.lock_timeout = lock_timeout

    def claim(self, worker_id: str) -> IngestionJob | None:
        now = utcnow()
        stale = now - timedelta(seconds=self.lock_timeout)
        claimable = or_(
            and_(IngestionJob.status == "queued", IngestionJob.run_after <= now),
            and_(IngestionJob.status == "running", IngestionJob.locked_at < stale),
        )
        with self.db.session() as session:
            job = session.scalar(
                select(IngestionJob)
                .where(claimable)
                .order_by(IngestionJob.run_after)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if job is None:
                return None
            won = session.execute(
                update(IngestionJob)
                .where(IngestionJob.id == job.id, claimable)
                .values(status="running", locked_at=now, locked_by=worker_id,
                        attempts=IngestionJob.attempts + 1)
                .execution_options(synchronize_session=False)
            ).rowcount
            if not won:
                return None
            session.refresh(job)
            created = job.created_at.replace(tzinfo=job.created_at.tzinfo or now.tzinfo)
            INGESTION_QUEUE_WAIT.observe(max((now - created).total_seconds(), 0))
            return job

    def succeed(self, job_id: str, worker_id: str) -> None:
        with self.db.session() as session:
            job = session.get(IngestionJob, job_id)
            if job and job.locked_by == worker_id:
                job.status, job.finished_at, job.error = "succeeded", utcnow(), None
                INGESTION_JOBS.labels("succeeded").inc()

    def fail(self, job_id: str, worker_id: str, error: str, permanent: bool = False) -> str:
        with self.db.session() as session:
            job = session.get(IngestionJob, job_id)
            if job is None or job.locked_by != worker_id:
                return "lost"
            version = session.get(DocumentVersion, job.version_id)
            job.error = error[:2000]
            if permanent or job.attempts >= job.max_attempts:
                job.status, job.finished_at = "dead", utcnow()
                if version and version.status in ("queued", "processing"):
                    version.status, version.error = "failed", error[:2000]
            else:
                job.status = "queued"
                delay = self.backoff_seconds * 2 ** (job.attempts - 1)
                job.run_after = utcnow() + timedelta(seconds=delay)
                if version and version.status == "processing":
                    version.status = "queued"
            INGESTION_JOBS.labels(job.status).inc()
            return job.status
