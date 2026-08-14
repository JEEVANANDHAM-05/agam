import torch
import clip
from PIL import Image
import numpy as np
from typing import List, Dict, Any

from app.config_style_vocab import STYLE_LABELS, DEFAULT_STYLE_THRESHOLD

# Standard CLIP loading (Agam default)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=DEVICE)


def generate_tags(image_path, tags_list=None):
    """
    [DEPRECATED in clip_service] Delegates to BLIP image captioning in blip_service.py.
    """
    from app.services.blip_service import generate_tags as blip_generate_tags
    return blip_generate_tags(image_path, tags_list=tags_list)



def classify_style_multi_label(image_path: str, threshold: float = DEFAULT_STYLE_THRESHOLD) -> List[Dict[str, Any]]:
    """
    Multi-label zero-shot CLIP classification against STYLE_LABELS vocabulary.
    Returns all labels clearing confidence threshold (or [] if unclassified).
    """
    try:
        image = preprocess(Image.open(image_path)).unsqueeze(0).to(DEVICE)
        prompts = [f"a photo of a {style} style property interior" for style in STYLE_LABELS]
        text = clip.tokenize(prompts).to(DEVICE)

        with torch.no_grad():
            image_features = model.encode_image(image)
            text_features = model.encode_text(text)

            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)

            similarity = (image_features @ text_features.T).softmax(dim=-1)[0].cpu().numpy()

        results = []
        for idx, score in enumerate(similarity):
            if score >= threshold:
                results.append({"tag": STYLE_LABELS[idx], "confidence": round(float(score), 3)})

        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results
    except Exception:
        # Fallback simulation if image not found during dev/test
        return []


def generate_embedding(image_path):
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        embedding = model.encode_image(image)
    return embedding.cpu().numpy()[0]


def encode_text(query):
    text = clip.tokenize([query]).to(DEVICE)
    with torch.no_grad():
        embedding = model.encode_text(text)
    return embedding.cpu().numpy()