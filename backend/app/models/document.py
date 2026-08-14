from sqlalchemy import Column, Integer, String, ForeignKey, DateTime
from sqlalchemy.sql import func
from app.database import Base

# Allowed document types
DOCUMENT_TYPES = {"inspection_report", "disclosure", "title_report", "other"}


class Document(Base):
    """
    Uploaded documents (inspection reports, disclosures, title reports).
    Stored in secure_docs/ — NOT publicly accessible via static mount.
    Served exclusively through authenticated API endpoints.
    """
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    property_id = Column(Integer, ForeignKey("properties.id"), index=True, nullable=False)
    uploaded_by = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)

    # inspection_report | disclosure | title_report | other
    doc_type = Column(String, nullable=False, default="other")

    # Path inside secure_docs/ (not a public URL)
    file_path = Column(String, nullable=False)
    original_filename = Column(String)

    # AI extraction result (JSON string) — populated by Document Agent
    analysis_result = Column(String, default=None)

    # Async job status tracking (pending | processing | completed | failed)
    status = Column(String, nullable=False, default="pending")
    job_id = Column(String, nullable=True)
    error_message = Column(String, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
