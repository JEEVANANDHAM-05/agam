"""
Job Enqueuer for Arq Background Worker & Asynchronous Fallback Pool.

Guarantees sub-200ms document upload response times by offloading graph executions.
"""

import os
import uuid
import logging
import threading
import asyncio
from typing import Dict, Any, Optional

from app.workers.worker import run_due_diligence_job, parse_redis_url

logger = logging.getLogger("agam.workers.job_queue")


def enqueue_document_analysis(doc_id: int, property_id: int) -> str:
    """
    Enqueues due-diligence & anti-fraud analysis for a document.
    Returns a unique job_id string immediately.
    """
    job_id = f"job-{uuid.uuid4().hex[:12]}"
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")

    # Try Arq Redis queue enqueue
    try:
        from arq import create_pool
        redis_settings = parse_redis_url(redis_url)

        async def _async_enqueue():
            pool = await create_pool(redis_settings)
            job = await pool.enqueue_job("run_due_diligence_job", doc_id, _job_id=job_id)
            await pool.close()
            return job.job_id if job else job_id

        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.create_task(_async_enqueue())
        else:
            loop.run_until_complete(_async_enqueue())

        logger.info(f"Enqueued document {doc_id} analysis to Arq Redis pool with job_id: {job_id}")
        return job_id

    except Exception as e:
        logger.debug(f"Redis Arq pool unavailable ({e}). Triggering async fallback worker task.")

    # Fallback Mode: Execute in background thread so request returns immediately (<200ms)
    def _run_in_background():
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(run_due_diligence_job({}, doc_id=doc_id))
            loop.close()
        except Exception as ex:
            logger.error(f"Fallback background worker error for document {doc_id}: {ex}")

    thread = threading.Thread(target=_run_in_background, daemon=True)
    thread.start()
    logger.info(f"Started async background thread for document {doc_id} with job_id: {job_id}")

    return job_id
