from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session
from app.dependencies import get_db, get_current_user
from app.models.property import Property
from app.models.property_image import PropertyImage
from app.models.user import User
from typing import Optional
from jose import JWTError, jwt
import json, datetime

router = APIRouter(prefix="/properties", tags=["Properties"])

# ── Auth helpers ──────────────────────────────────────────────────────────────

def get_optional_user(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    """Returns the authenticated user from a Bearer token, or None if not present/valid."""
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return None
    token = auth.split(" ", 1)[1]
    try:
        from app.services.auth_service import SECRET_KEY, ALGORITHM
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            return None
        return db.query(User).filter(User.username == username).first()
    except JWTError:
        return None


def get_seller_user(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role not in ("seller", "admin"):
        raise HTTPException(status_code=403, detail="Seller account required")
    return current_user


# ── Serialisers ───────────────────────────────────────────────────────────────

def _parse_images(prop: Property, db: Session) -> list:
    """Return gallery from property_images table; fall back to legacy JSON blob."""
    rows = db.query(PropertyImage).filter(PropertyImage.property_id == prop.id).all()
    if rows:
        return [
            {
                "id": r.id,
                "url": r.image_url,
                "room": r.room_type,
                "quality": r.quality_score,
                "tags": json.loads(r.tags) if r.tags else [],
                "is_cover": r.is_cover,
            }
            for r in rows
        ]
    # Legacy fallback
    try:
        return json.loads(prop.gallery or "[]")
    except Exception:
        return []


def _serialize(prop: Property, db: Session, include_gallery: bool = True) -> dict:
    seller = db.query(User).filter(User.id == (prop.seller_id or prop.owner_id)).first()
    d = {
        "id": prop.id,
        "property_id": prop.property_id,
        "owner_id": prop.owner_id,
        "seller_id": prop.seller_id or prop.owner_id,
        "seller_name": seller.username if seller else "Seller",
        "title": prop.title,
        "location": prop.location,
        "price": prop.price,
        "bhk": prop.bhk,
        "sqft": prop.sqft,
        "furnishing": prop.furnishing,
        "status": prop.status or "published",
        "image": prop.image,
        "quality_score": prop.quality_score,
        "room_type": prop.room_type,
        "ai_verified": prop.ai_verified,
        "moderation_status": prop.moderation_status,
        "tags": json.loads(prop.tags) if prop.tags else [],
        "detections": json.loads(prop.detections) if prop.detections else [],
        "raw_quality": json.loads(prop.raw_quality) if prop.raw_quality else {},
        "created_at": prop.created_at.isoformat() if prop.created_at else None,
    }
    if include_gallery:
        d["gallery"] = _parse_images(prop, db)
    return d


# ── Pydantic schemas ──────────────────────────────────────────────────────────

from pydantic import BaseModel

class PropertyCreate(BaseModel):
    title: str
    location: str
    price: str
    bhk: str
    sqft: Optional[str] = None
    furnishing: str
    image: str = ""
    quality_score: float = 0.0
    room_type: str = "unclassified"
    tags: list = []
    gallery: list = []
    status: str = "draft"


class PropertyUpdate(BaseModel):
    title: Optional[str] = None
    location: Optional[str] = None
    price: Optional[str] = None
    bhk: Optional[str] = None
    sqft: Optional[str] = None
    furnishing: Optional[str] = None
    image: Optional[str] = None
    quality_score: Optional[float] = None
    room_type: Optional[str] = None
    tags: Optional[list] = None
    status: Optional[str] = None  # draft | published | under_offer | sold


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/mine")
def get_my_properties(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_seller_user),
):
    """Seller-only: returns all listings owned by the current user."""
    props = db.query(Property).filter(
        (Property.seller_id == current_user.id) | (Property.owner_id == current_user.id)
    ).order_by(Property.created_at.desc()).all()
    return {"properties": [_serialize(p, db, include_gallery=False) for p in props], "total": len(props)}


@router.get("/")
def get_properties(
    request: Request,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    """
    Public: returns all approved+published listings.
    Sellers see their own (any status). Admins see all.
    """
    if current_user and current_user.role == "seller":
        props = db.query(Property).filter(
            (Property.seller_id == current_user.id) | (Property.owner_id == current_user.id)
        ).all()
    elif current_user and current_user.role == "admin":
        props = db.query(Property).all()
    else:
        props = db.query(Property).filter(
            Property.moderation_status == "approved",
            Property.status.in_(["published", None]),
        ).all()

    return {"properties": [_serialize(p, db, include_gallery=False) for p in props], "total": len(props)}


@router.post("/")
def create_property(
    prop_in: PropertyCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_seller_user),
):
    """Seller-only: creates a new property (defaults to draft status)."""
    pid = f"PRO-{int(datetime.datetime.now().timestamp())}"
    new_prop = Property(
        property_id=pid,
        owner_id=current_user.id,
        seller_id=current_user.id,
        title=prop_in.title,
        location=prop_in.location,
        price=prop_in.price,
        bhk=prop_in.bhk,
        sqft=prop_in.sqft,
        furnishing=prop_in.furnishing,
        image=prop_in.image,
        quality_score=prop_in.quality_score,
        room_type=prop_in.room_type,
        tags=json.dumps(prop_in.tags),
        gallery=json.dumps(prop_in.gallery),
        detections=json.dumps([]),
        raw_quality=json.dumps({}),
        ai_verified=bool(prop_in.quality_score and prop_in.quality_score >= 7),
        moderation_status="approved",
        status=prop_in.status,
    )
    db.add(new_prop)
    db.commit()
    db.refresh(new_prop)

    # Automatically create PropertyImage rows for all gallery images
    if prop_in.gallery:
        for item in prop_in.gallery:
            if isinstance(item, dict):
                img_url = item.get("url") or item.get("image_url")
                if img_url:
                    is_c = bool(item.get("is_cover") or (img_url == prop_in.image))
                    p_img = PropertyImage(
                        property_id=new_prop.id,
                        image_url=img_url,
                        room_type=item.get("room") or item.get("room_type") or "unclassified",
                        quality_score=float(item.get("quality") or item.get("quality_score") or 0.0),
                        tags=json.dumps(item.get("tags") or []),
                        is_cover=is_c
                    )
                    db.add(p_img)
        db.commit()

    return _serialize(new_prop, db)


@router.patch("/{property_id}")
def update_property(
    property_id: str,
    updates: PropertyUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_seller_user),
):
    """Seller-only, owner-only: edit fields or change status (e.g. draft → published)."""
    prop = _find_property(property_id, db)
    if not prop:
        raise HTTPException(status_code=404, detail="Property not found")

    owner = prop.seller_id or prop.owner_id
    if current_user.role != "admin" and owner != current_user.id:
        raise HTTPException(status_code=403, detail="You do not own this property")

    VALID_STATUSES = {"draft", "published", "under_offer", "sold"}
    if updates.status and updates.status not in VALID_STATUSES:
        raise HTTPException(status_code=400, detail=f"Invalid status. Must be one of: {VALID_STATUSES}")

    for field, value in updates.model_dump(exclude_none=True).items():
        if field == "tags":
            setattr(prop, field, json.dumps(value))
        else:
            setattr(prop, field, value)

    db.commit()
    db.refresh(prop)
    return _serialize(prop, db)


@router.get("/{property_id}")
def get_property(property_id: str, db: Session = Depends(get_db)):
    """Returns a single property by property_id or numeric id."""
    prop = _find_property(property_id, db)
    if not prop:
        raise HTTPException(status_code=404, detail="Property not found")
    return _serialize(prop, db)


@router.post("/{prop_id}/report")
def report_property(prop_id: int, db: Session = Depends(get_db)):
    prop = db.query(Property).filter(Property.id == prop_id).first()
    if not prop:
        raise HTTPException(status_code=404, detail="Property not found")
    prop.report_count = (prop.report_count or 0) + 1
    if prop.report_count >= 1:
        prop.moderation_status = "flagged"
        prop.moderation_reason = f"Reported by {prop.report_count} user(s)"
    db.commit()
    return {"status": "success", "report_count": prop.report_count}


# ── Helper ────────────────────────────────────────────────────────────────────

def _find_property(property_id: str, db: Session) -> Optional[Property]:
    prop = db.query(Property).filter(Property.property_id == property_id).first()
    if not prop:
        try:
            prop = db.query(Property).filter(Property.id == int(property_id)).first()
        except ValueError:
            pass
    return prop


# ── Phase 7: Seller Coach Suggestions ─────────────────────────────────────────

@router.get("/{id}/coach-suggestions")
def get_seller_coach_suggestions(id: int, db: Session = Depends(get_db)):
    """
    Returns AI Seller Coach suggestions for optimizing photo quality and listing claims.
    """
    from app.agents.coach.chain import SellerCoachChain

    coach = SellerCoachChain()
    suggestions = coach.analyze_property(db=db, property_id=id)
    if "error" in suggestions:
        raise HTTPException(status_code=404, detail=suggestions["error"])
    return suggestions

