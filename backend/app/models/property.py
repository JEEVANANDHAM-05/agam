from sqlalchemy import Column, Integer, String, Float, Boolean, ForeignKey, DateTime
from sqlalchemy.sql import func
from app.database import Base


class Property(Base):
    __tablename__ = "properties"

    id = Column(Integer, primary_key=True, index=True)
    property_id = Column(String, unique=True, index=True)   # e.g. PRO-1720000000

    # ── Ownership ────────────────────────────────────────────────────────────
    owner_id = Column(Integer, ForeignKey("users.id"), index=True)   # legacy alias
    seller_id = Column(Integer, ForeignKey("users.id"), index=True)  # Phase 1 canonical

    # ── Listing details ──────────────────────────────────────────────────────
    title = Column(String)
    location = Column(String)
    price = Column(String)
    bhk = Column(String)
    sqft = Column(String)
    furnishing = Column(String)

    # ── Transaction lifecycle ─────────────────────────────────────────────────
    # draft | published | under_offer | sold
    status = Column(String, default="draft")

    # ── AI analysis (aggregate across images) ────────────────────────────────
    image = Column(String)          # cover image URL (denormalised for fast list rendering)
    quality_score = Column(Float)
    room_type = Column(String)
    tags = Column(String, default="[]")         # JSON list of top tags
    detections = Column(String, default="[]")   # JSON list (kept for compat)
    raw_quality = Column(String, default="{}")  # JSON quality metrics

    # ── Flags ────────────────────────────────────────────────────────────────
    ai_verified = Column(Boolean, default=False)

    # ── Moderation ───────────────────────────────────────────────────────────
    moderation_status = Column(String, default="approved")  # approved | pending | flagged | rejected
    moderation_reason = Column(String, default="")
    report_count = Column(Integer, default=0)

    # ── Legacy flat gallery JSON (kept for backward compat during migration) ──
    gallery = Column(String, default="[]")

    # ── Timestamps ───────────────────────────────────────────────────────────
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    processed_at = Column(DateTime(timezone=True), onupdate=func.now())
