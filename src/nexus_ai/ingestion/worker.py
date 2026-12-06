"""Background worker. Run any number of these against PostgreSQL."""

import logging
import os
import socket
import threading
import uuid

from nexus_ai.ingestion.extractors import ExtractionError
from nexus_ai.ingestion.jobs import JobQueue
from nexus_ai.ingestion.pipeline import IngestionPipeline

logger = logging.getLogger(__name__)


class Worker:
    def __init__(self, queue: JobQueue, pipeline: IngestionPipeline, poll_seconds: float = 1.0):
        self.queue = queue
        self.pipeline = pipeline
        self.poll_seconds = poll_seconds
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self.stop_event = threading.Event()

    def run_once(self) -> bool:
        job = self.queue.claim(self.worker_id)
        if job is None:
            return False
        if job.attempts > job.max_attempts:
            self.queue.fail(job.id, self.worker_id, "Worker died repeatedly", permanent=True)
            return True
        try:
            self.pipeline.run(job.version_id)
        except ExtractionError as exc:
            self.queue.fail(job.id, self.worker_id, str(exc), permanent=True)
        except Exception as exc:
            logger.exception("ingestion job %s failed", job.id)
            self.queue.fail(job.id, self.worker_id, f"{type(exc).__name__}: {exc}")
        else:
            self.queue.succeed(job.id, self.worker_id)
        return True

    def drain(self) -> int:
        processed = 0
        while self.run_once():
            processed += 1
        return processed

    def run_forever(self) -> None:
        logger.info("worker %s started", self.worker_id)
        while not self.stop_event.is_set():
            try:
                busy = self.run_once()
            except Exception:
                logger.exception("worker loop error")
                busy = False
            if not busy:
                self.stop_event.wait(self.poll_seconds)

    def start_thread(self) -> threading.Thread:
        thread = threading.Thread(target=self.run_forever, name="ingestion-worker", daemon=True)
        thread.start()
        return thread
