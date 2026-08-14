"""
Phase 7 — Seller Coach Agent Chain.

Analyzes property photo quality scores, tags, and listing details to provide
actionable recommendations for sellers to optimize listing visibility and click-through rates.
"""

import json
import logging
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from app.agents.common.llm import get_cloud_llm
from app.agents.common.tracing import traced_node

logger = logging.getLogger("agam.agents.coach.chain")


class SellerCoachChain:

    @traced_node("seller_coach_analysis")
    def analyze_property(self, db: Session, property_id: int) -> Dict[str, Any]:
        """
        Analyzes a property's photos, quality scores, and text details, returning
        actionable optimization suggestions for the seller dashboard.
        """
        from app.models.property import Property
        from app.models.property_image import PropertyImage

        prop = db.query(Property).filter(Property.id == property_id).first()
        if not prop:
            return {"error": "Property not found"}

        images = db.query(PropertyImage).filter(PropertyImage.property_id == property_id).all()

        image_data = [
            {
                "id": img.id,
                "room_type": img.room_type or "unclassified",
                "quality_score": img.quality_score or 0.0,
                "tags": json.loads(img.tags) if img.tags else [],
                "is_cover": img.is_cover
            }
            for img in images
        ]

        tags = json.loads(prop.tags) if prop.tags else []

        llm = get_cloud_llm()

        prompt = f"""
        You are Agam Seller Coach, an expert real estate marketing advisor.
        Analyze this property listing performance metrics and provide actionable suggestions for the seller:

        Property Title: {prop.title}
        Location: {prop.location}
        Price: {prop.price}
        BHK: {prop.bhk}
        Overall Quality Score: {prop.quality_score} / 10.0
        Listing Description/Tags: {', '.join(tags)}

        Uploaded Photo Metrics:
        {json.dumps(image_data)}

        Return a JSON object with:
        - "overall_listing_health": "Excellent | Good | Needs Improvement | Action Required"
        - "health_score": float (0.0 to 10.0)
        - "actionable_suggestions": list of 3-5 specific recommendations (e.g. "Reshoot kitchen photo — quality score is 3.2/10")
        - "description_enhancements": list of points to add to description based on detected photo features
        - "photo_quality_tips": list of photography tips to improve score
        """

        try:
            response = llm.invoke(prompt)
            text_content = response.content if hasattr(response, "content") else str(response)

            cleaned = text_content.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]

            parsed = json.loads(cleaned.strip())
            parsed["property_id"] = property_id
            return parsed

        except Exception as e:
            logger.warning(f"Seller Coach LLM error: {e}. Executing rule-based coach fallback.")
            return self._build_rule_based_suggestions(prop, image_data)

    def _build_rule_based_suggestions(self, prop: Any, image_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Deterministic rule-based fallback seller coach recommendations."""
        suggestions = []
        desc_tips = []
        photo_tips = []

        low_q_images = [img for img in image_data if img.get("quality_score", 0.0) < 5.5]
        for img in low_q_images:
            room = img.get("room_type", "photo").replace("_", " ").title()
            suggestions.append(f"Reshoot the {room} photo — current AI quality score is {img.get('quality_score'):.1f}/10.")

        if not any(img.get("is_cover") for img in image_data) and image_data:
            suggestions.append("Set a high-scoring cover image to increase buyer click-through rate by 35%.")

        room_types = {img.get("room_type") for img in image_data if img.get("room_type")}
        if "kitchen" in room_types:
            desc_tips.append("Highlight modular kitchen fittings detected in your photo gallery.")
        if "bathroom" in room_types:
            desc_tips.append("Mention modern bathroom fixtures in your description.")

        if len(image_data) < 5:
            photo_tips.append("Upload at least 5-8 high-resolution photos showing every main room and balcony.")
        photo_tips.append("Ensure photos are well-lit with natural sunlight during morning or early afternoon.")

        score = prop.quality_score if prop.quality_score else 7.0
        health = "Good" if score >= 7.0 else "Needs Improvement"

        return {
            "property_id": prop.id,
            "overall_listing_health": health,
            "health_score": round(score, 1),
            "actionable_suggestions": suggestions if suggestions else ["Your photo gallery looks great! Keep pricing competitive to attract buyer inquiries."],
            "description_enhancements": desc_tips if desc_tips else ["Add details about local transportation and neighborhood amenities."],
            "photo_quality_tips": photo_tips
        }
