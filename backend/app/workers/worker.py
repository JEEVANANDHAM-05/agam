"""
Arq Worker Process for Background Job Execution.

Moves Phase 1 (Due-Diligence Agent) and Phase 2 (Verification Agent) execution off
FastAPI's synchronous request path into asynchronous background jobs broker by Redis.
"""

import os
import json
import logging
import asyncio
from typing import Dict, Any, Optional

from app.database import SessionLocal
from app.models.document import Document
from app.agents.due_diligence.graph import DueDiligenceGraphPipeline
from app.agents.verification.graph import VerificationGraphPipeline

logger = logging.getLogger("agam.workers.worker")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")


async def run_due_diligence_job(ctx: Dict[str, Any], doc_id: int):
    """
    Background job that executes Phase 1 Due-Diligence LangGraph pipeline.
    Status lifecycle: pending -> processing -> completed | failed.
    """
    logger.info(f"[JOB START] Starting due-diligence analysis for document {doc_id}")

    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            logger.error(f"Document {doc_id} not found in database.")
            return

        doc.status = "processing"
        db.commit()

        pipeline = DueDiligenceGraphPipeline()
        report = pipeline.run(
            file_path=doc.file_path,
            doc_type=doc.doc_type,
            property_id=doc.property_id,
            db=db
        )

        doc.analysis_result = json.dumps(report)
        doc.status = "completed"
        doc.error_message = None
        db.commit()
        logger.info(f"[JOB SUCCESS] Due-diligence report completed for document {doc_id}")

        # Automatically trigger Phase 2 Verification Agent after Due-Diligence completes
        await run_verification_job(ctx, property_id=doc.property_id)

    except Exception as e:
        logger.error(f"[JOB FAILED] Error processing document {doc_id}: {e}")
        if 'doc' in locals() and doc:
            doc.status = "failed"
            doc.error_message = str(e)
            db.commit()
    finally:
        db.close()


async def run_verification_job(ctx: Dict[str, Any], property_id: int):
    """
    Background job that executes Phase 2 Verification / Anti-Fraud agent graph.
    """
    logger.info(f"[JOB START] Starting anti-fraud verification check for property {property_id}")

    db = SessionLocal()
    try:
        pipeline = VerificationGraphPipeline()
        flags = pipeline.run(property_id=property_id, db=db)
        logger.info(f"[JOB SUCCESS] Verification complete for property {property_id}: {len(flags)} flags generated.")
    except Exception as e:
        logger.error(f"[JOB ERROR] Verification failed for property {property_id}: {e}")
    finally:
        db.close()


def parse_redis_url(url: str):
    try:
        from arq.connections import RedisSettings
        # Parse redis://host:port or fallback
        clean_url = url.replace("redis://", "")
        parts = clean_url.split(":")
        host = parts[0] if parts else "localhost"
        port = int(parts[1]) if len(parts) > 1 else 6379
        return RedisSettings(host=host, port=port)
    except Exception:
        return None


class WorkerSettings:
    """Arq Worker settings configuration."""
    functions = [run_due_diligence_job, run_verification_job]
    redis_settings = parse_redis_url(REDIS_URL)

