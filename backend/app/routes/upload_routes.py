from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from app.dependencies import get_db, get_current_user
from app.models.user import User
from app.models.property_image import PropertyImage
from app.services.search_service import analyze_image
from app.vector_store.faiss_index import store_vector
from app.services.clip_service import generate_embedding
import os, uuid, json
from typing import Optional

router = APIRouter(prefix="/upload", tags=["Upload"])

UPLOAD_DIR = "uploads"
ALLOWED_MIME_PREFIXES = ("image/jpeg", "image/png", "image/webp", "image/gif", "image/avif")

os.makedirs(UPLOAD_DIR, exist_ok=True)


def _validate_image_content(data: bytes) -> bool:
    """Validate file by magic bytes (not extension or content-type header)."""
    # JPEG: FF D8 FF
    if data[:3] == b"\xff\xd8\xff":
        return True
    # PNG: 89 50 4E 47
    if data[:4] == b"\x89PNG":
        return True
    # WebP: RIFF....WEBP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True
    # GIF: GIF87a or GIF89a
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return True
    # AVIF/HEIF: check ftyp box
    if data[4:8] == b"ftyp":
        return True
    return False


@router.post("/")
async def upload_image(
    file: UploadFile = File(...),
    property_id: Optional[int] = Form(None),
    is_cover: Optional[bool] = Form(False),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Upload an image. If property_id is provided, creates a PropertyImage row.
    Returns analysis results plus the image URL and PropertyImage id.
    """
    # Read file content
    content = await file.read()

    # Validate magic bytes — reject anything that's not a real image
    if not _validate_image_content(content):
        raise HTTPException(
            status_code=400,
            detail="File is not a recognised image format. Accepted: JPEG, PNG, WebP, GIF, AVIF."
        )

    # Generate a collision-proof filename
    original_ext = os.path.splitext(file.filename or "image")[1].lower() or ".jpg"
    if original_ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"):
        original_ext = ".jpg"
    unique_name = f"{uuid.uuid4().hex}{original_ext}"
    file_path = os.path.join(UPLOAD_DIR, unique_name)

    with open(file_path, "wb") as f:
        f.write(content)

    # Run AI analysis
    try:
        analysis = analyze_image(file_path)
    except Exception as e:
        analysis = {
            "room_type": "unclassified",
            "quality_score": 0.0,
            "tags": [],
            "detections": [],
            "insights": {},
            "verification_status": "Unverified",
        }

    image_url = f"/uploads/{unique_name}"
    quality = float(analysis.get("quality_score", 0.0))
    room = analysis.get("room_type", "unclassified")
    tags = analysis.get("tags", [])

    # Store CLIP embedding in FAISS if possible
    prop_image_id: Optional[int] = None
    try:
        embedding = generate_embedding(file_path)

        if property_id is not None:
            # Create PropertyImage row first to get its ID
            prop_img = PropertyImage(
                property_id=property_id,
                image_url=image_url,
                room_type=room,
                quality_score=quality,
                tags=json.dumps(tags),
                is_cover=bool(is_cover),
            )
            db.add(prop_img)
            db.commit()
            db.refresh(prop_img)
            prop_image_id = prop_img.id

            # Store vector with real PropertyImage ID
            store_vector(embedding, property_image_id=prop_img.id)
        else:
            store_vector(embedding, property_image_id=-1)

    except Exception as e:
        # CLIP or FAISS not available — continue without embedding
        if property_id is not None:
            prop_img = PropertyImage(
                property_id=property_id,
                image_url=image_url,
                room_type=room,
                quality_score=quality,
                tags=json.dumps(tags),
                is_cover=bool(is_cover),
            )
            db.add(prop_img)
            db.commit()
            db.refresh(prop_img)
            prop_image_id = prop_img.id

    return {
        "filename": unique_name,
        "image_url": image_url,
        "property_image_id": prop_image_id,
        "name": file.filename,
        "analysis": {
            "room_type": room,
            "room": room,
            "quality_score": quality,
            "quality": quality,
            "tags": tags,
            "detections": analysis.get("detections", []),
            "insights": analysis.get("insights", {}),
            "verification_status": analysis.get("verification_status", "Unverified"),
        },
    }