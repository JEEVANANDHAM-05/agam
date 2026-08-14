from sqlalchemy import Column, Integer, String, Float, Boolean, ForeignKey, DateTime
from sqlalchemy.sql import func
from app.database import Base


class PropertyImage(Base):
    """
    One row per uploaded image.  A Property has many PropertyImages.
    Replaces the flat `gallery` JSON column on Property for proper querying.
    """
    __tablename__ = "property_images"

    id = Column(Integer, primary_key=True, index=True)
    property_id = Column(Integer, ForeignKey("properties.id"), index=True, nullable=False)

    image_url = Column(String, nullable=False)
    room_type = Column(String, default="unclassified")
    quality_score = Column(Float, default=0.0)
    tags = Column(String, default="[]")     # JSON list
    style_tags = Column(String, default="[]") # JSON list of style objects [{tag, confidence}]
    is_cover = Column(Boolean, default=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
