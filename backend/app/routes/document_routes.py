from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
import os, uuid, json
from typing import Optional, List

from app.dependencies import get_db, get_current_user
from app.models.user import User
from app.models.property import Property
from app.models.property_image import PropertyImage
from app.models.document import Document, DOCUMENT_TYPES
from app.services.document_agent import DocumentAgent
from app.workers.job_queue import enqueue_document_analysis

router = APIRouter(prefix="/documents", tags=["Documents & Due Diligence"])

SECURE_DOCS_DIR = "secure_docs"
os.makedirs(SECURE_DOCS_DIR, exist_ok=True)


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    property_id: int = Form(...),
    doc_type: str = Form("inspection_report"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Upload a property document (e.g. inspection_report, disclosure, title_report).
    Saves the file securely, enqueues background AI due-diligence job,
    and returns job_id + status="processing" immediately (<200ms).
    """
    prop = db.query(Property).filter(Property.id == property_id).first()
    if not prop:
        raise HTTPException(status_code=404, detail="Property not found")

    if doc_type not in DOCUMENT_TYPES:
        doc_type = "other"

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    original_name = file.filename or "document.pdf"
    ext = os.path.splitext(original_name)[1].lower()
    if ext not in (".pdf", ".txt", ".doc", ".docx"):
        ext = ".pdf"

    unique_filename = f"{uuid.uuid4().hex}{ext}"
    saved_path = os.path.join(SECURE_DOCS_DIR, unique_filename)

    with open(saved_path, "wb") as f:
        f.write(content)

    new_doc = Document(
        property_id=prop.id,
        uploaded_by=current_user.id,
        doc_type=doc_type,
        file_path=saved_path,
        original_filename=original_name,
        analysis_result=None,
        status="processing",
        job_id=None
    )
    db.add(new_doc)
    db.commit()
    db.refresh(new_doc)

    # Enqueue background Arq job (returns job_id immediately)
    job_id = enqueue_document_analysis(doc_id=new_doc.id, property_id=prop.id)

    new_doc.job_id = job_id
    db.commit()
    db.refresh(new_doc)

    return {
        "id": new_doc.id,
        "property_id": new_doc.property_id,
        "doc_type": new_doc.doc_type,
        "original_filename": new_doc.original_filename,
        "job_id": job_id,
        "status": "processing",
        "created_at": new_doc.created_at.isoformat() if new_doc.created_at else None,
        "message": "Document uploaded securely. Due-diligence analysis processing in background."
    }


@router.get("/{doc_id}/status")
def get_document_status(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Returns document processing status (pending | processing | completed | failed) and job_id for polling.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    return {
        "document_id": doc.id,
        "property_id": doc.property_id,
        "doc_type": doc.doc_type,
        "status": doc.status or "completed",
        "job_id": doc.job_id,
        "has_analysis": doc.analysis_result is not None,
        "analysis": json.loads(doc.analysis_result) if doc.analysis_result else None,
        "error_message": doc.error_message,
        "created_at": doc.created_at.isoformat() if doc.created_at else None
    }


@router.post("/{doc_id}/analyze")
def analyze_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Triggers/re-runs the Due-Diligence Agent as a background worker job.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    prop = db.query(Property).filter(Property.id == doc.property_id).first()
    seller_id = prop.seller_id or prop.owner_id if prop else None

    if current_user.role != "admin" and current_user.id not in (doc.uploaded_by, seller_id):
        raise HTTPException(status_code=403, detail="Not authorized to analyze this document")

    doc.status = "processing"
    db.commit()

    job_id = enqueue_document_analysis(doc_id=doc.id, property_id=doc.property_id)
    doc.job_id = job_id
    db.commit()

    return {
        "document_id": doc.id,
        "job_id": job_id,
        "status": "processing",
        "message": "Due-diligence analysis job enqueued."
    }


@router.get("/property/{property_id}")
def get_property_documents(
    property_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Lists all documents for a property with their AI analysis status.
    """
    docs = db.query(Document).filter(Document.property_id == property_id).order_by(Document.created_at.desc()).all()

    uploader_ids = {d.uploaded_by for d in docs}
    users = db.query(User).filter(User.id.in_(uploader_ids)).all() if uploader_ids else []
    user_map = {u.id: u.username for u in users}

    result = []
    for d in docs:
        result.append({
            "id": d.id,
            "property_id": d.property_id,
            "uploaded_by": d.uploaded_by,
            "uploader_name": user_map.get(d.uploaded_by, "User"),
            "doc_type": d.doc_type,
            "original_filename": d.original_filename,
            "status": d.status or "completed",
            "job_id": d.job_id,
            "has_analysis": d.analysis_result is not None,
            "analysis": json.loads(d.analysis_result) if d.analysis_result else None,
            "error_message": d.error_message,
            "created_at": d.created_at.isoformat() if d.created_at else None
        })

    return {"property_id": property_id, "documents": result, "total": len(result)}


@router.get("/property/{property_id}/synthesis")
def get_due_diligence_synthesis(
    property_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Generates a synthesized AI Due-Diligence Report cross-referencing all uploaded
    inspection documents with property photo quality & tags.
    """
    prop = db.query(Property).filter(Property.id == property_id).first()
    if not prop:
        raise HTTPException(status_code=404, detail="Property not found")

    docs = db.query(Document).filter(Document.property_id == property_id).all()
    doc_analyses = []
    for d in docs:
        if d.analysis_result:
            try:
                doc_analyses.append(json.loads(d.analysis_result))
            except Exception:
                pass

    images = db.query(PropertyImage).filter(PropertyImage.property_id == property_id).all()
    avg_quality = prop.quality_score or 7.5
    if images:
        avg_quality = sum(i.quality_score for i in images) / len(images)

    tags = json.loads(prop.tags) if prop.tags else []

    synthesis = DocumentAgent.synthesize_due_diligence(
        property_title=prop.title or "Property",
        property_price=prop.price or "$0",
        property_location=prop.location or "Location",
        image_quality_avg=avg_quality,
        photo_tags=tags,
        doc_analyses=doc_analyses
    )

    return {
        "property_id": prop.id,
        "property_title": prop.title,
        "document_count": len(docs),
        "analyzed_document_count": len(doc_analyses),
        "synthesis": synthesis
    }


@router.get("/{doc_id}/download")
def download_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Secure file download endpoint.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if not os.path.exists(doc.file_path):
        raise HTTPException(status_code=404, detail="File path does not exist")

    return FileResponse(
        doc.file_path,
        filename=doc.original_filename or "document.pdf",
        media_type="application/pdf"
    )
