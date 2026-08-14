"""
Room Classifier — CLIP zero-shot classification.

Uses the CLIP model already loaded in clip_service.py (no second model load).
Falls back to "unclassified" if CLIP is unavailable or the image can't be read.
Never returns a random guess.
"""

ROOM_LABELS = [
    "living room",
    "bedroom",
    "kitchen",
    "bathroom",
    "balcony",
    "dining room",
    "study room",
    "garage",
    "staircase",
    "exterior",
]


def classify_room(image_path: str) -> str:
    """
    Classify the room type of an image using CLIP zero-shot similarity.
    Returns the best-matching label from ROOM_LABELS, or 'unclassified' on error.
    """
    try:
        import torch
        import clip
        from PIL import Image
        from app.services.clip_service import model, preprocess, DEVICE

        image = preprocess(Image.open(image_path)).unsqueeze(0).to(DEVICE)
        text = clip.tokenize([f"a photo of a {label}" for label in ROOM_LABELS]).to(DEVICE)

        with torch.no_grad():
            image_features = model.encode_image(image)
            text_features = model.encode_text(text)
            # Cosine similarity
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarity = (image_features @ text_features.T).softmax(dim=-1)

        best_idx = similarity[0].argmax().item()
        return ROOM_LABELS[best_idx]

    except Exception:
        # CLIP not installed, image unreadable, or GPU OOM — never random
        return "unclassified"