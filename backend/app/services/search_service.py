from typing import Optional, List
from app.services.room_classifier import classify_room
from app.services.clip_service import generate_embedding, encode_text
from app.services.blip_service import generate_tags
from app.services.quality_service import quality_score
from app.services.object_detection import detect_property_objects
from app.vector_store.faiss_index import store_vector, search_vector
from app.services.automation_pipeline import AutomationPipeline


def analyze_image(image_path: str):
    """
    Unified analysis pipeline combining all Agam AI models with fusion logic.
    """
    pipeline_result = AutomationPipeline.analyze_image(image_path)
    return pipeline_result


def search_properties_semantic(query: str, candidate_image_ids: Optional[List[int]] = None) -> List[int]:
    """
    Semantic search using CLIP embeddings and pre-filtered FAISS vector retrieval.
    """
    query_vector = encode_text(query)
    results = search_vector(query_vector, candidate_image_ids=candidate_image_ids)
    return results