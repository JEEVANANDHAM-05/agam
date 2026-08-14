"""
Property Verification Flag Model for Phase 2 Anti-Fraud & Verification Agent.
"""

from sqlalchemy import Column, Integer, String, Boolean, ForeignKey, DateTime
from sqlalchemy.sql import func
from app.database import Base


class PropertyVerificationFlag(Base):
    """
    Stores anti-fraud / discrepancy flags detected between listing descriptions,
    photo room distribution, and due-diligence document inspection findings.
    """
    __tablename__ = "property_verification_flags"

    id = Column(Integer, primary_key=True, index=True)
    property_id = Column(Integer, ForeignKey("properties.id"), index=True, nullable=False)

    flag_type = Column(String, nullable=False)   # e.g. bedroom_count_mismatch, defect_unmentioned
    severity = Column(String, nullable=False, default="medium")  # low | medium | high
    explanation = Column(String, nullable=False)

    resolved = Column(Boolean, default=False, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    resolved_at = Column(DateTime(timezone=True), nullable=True)
