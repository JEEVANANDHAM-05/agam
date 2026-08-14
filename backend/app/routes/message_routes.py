from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
from app.dependencies import get_db, get_current_user
from app.models.user import User
from app.models.property import Property
from app.models.message import Message

router = APIRouter(prefix="/messages", tags=["Messages"])

# ── Schemas ────────────────────────────────────────────────────────────────────

class MessageCreate(BaseModel):
    property_id: int
    body: str
    recipient_id: Optional[int] = None  # Auto-resolved if not provided


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/", status_code=status.HTTP_201_CREATED)
def send_message(
    msg_in: MessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Send a direct message regarding a property.
    If recipient_id is not specified, it defaults to the property seller/owner.
    """
    if not msg_in.body or not msg_in.body.strip():
        raise HTTPException(status_code=400, detail="Message body cannot be empty")

    prop = db.query(Property).filter(Property.id == msg_in.property_id).first()
    if not prop:
        raise HTTPException(status_code=404, detail="Property not found")

    seller_id = prop.seller_id or prop.owner_id

    # Auto-resolve recipient
    if msg_in.recipient_id:
        recipient_id = msg_in.recipient_id
    else:
        # If current user is buyer -> recipient is seller
        # If current user is seller -> recipient is buyer (if specified)
        if current_user.id != seller_id:
            recipient_id = seller_id
        else:
            raise HTTPException(status_code=400, detail="Recipient ID is required for sellers responding to inquiries")

    if recipient_id == current_user.id:
        raise HTTPException(status_code=400, detail="You cannot message yourself")

    new_msg = Message(
        property_id=prop.id,
        sender_id=current_user.id,
        recipient_id=recipient_id,
        body=msg_in.body.strip(),
    )
    db.add(new_msg)
    db.commit()
    db.refresh(new_msg)

    sender = db.query(User).filter(User.id == new_msg.sender_id).first()
    recipient = db.query(User).filter(User.id == new_msg.recipient_id).first()

    return {
        "id": new_msg.id,
        "property_id": new_msg.property_id,
        "sender_id": new_msg.sender_id,
        "sender_name": sender.username if sender else "User",
        "recipient_id": new_msg.recipient_id,
        "recipient_name": recipient.username if recipient else "User",
        "body": new_msg.body,
        "created_at": new_msg.created_at.isoformat() if new_msg.created_at else datetime.now().isoformat(),
        "read_at": new_msg.read_at.isoformat() if new_msg.read_at else None,
    }


@router.get("/property/{property_id}")
def get_property_messages(
    property_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Get all messages for a specific property.
    Scoped strictly to participants (sender or recipient) or platform admins.
    """
    prop = db.query(Property).filter(Property.id == property_id).first()
    if not prop:
        raise HTTPException(status_code=404, detail="Property not found")

    seller_id = prop.seller_id or prop.owner_id

    # Fetch messages where current_user is sender or recipient
    if current_user.role == "admin":
        messages = db.query(Message).filter(Message.property_id == property_id).order_by(Message.created_at.asc()).all()
    else:
        messages = db.query(Message).filter(
            Message.property_id == property_id,
            (Message.sender_id == current_user.id) | (Message.recipient_id == current_user.id)
        ).order_by(Message.created_at.asc()).all()

    # User lookup map
    user_ids = set()
    for m in messages:
        user_ids.add(m.sender_id)
        user_ids.add(m.recipient_id)

    users = db.query(User).filter(User.id.in_(user_ids)).all() if user_ids else []
    user_map = {u.id: u.username for u in users}

    result = []
    for m in messages:
        result.append({
            "id": m.id,
            "property_id": m.property_id,
            "sender_id": m.sender_id,
            "sender_name": user_map.get(m.sender_id, "User"),
            "recipient_id": m.recipient_id,
            "recipient_name": user_map.get(m.recipient_id, "User"),
            "body": m.body,
            "created_at": m.created_at.isoformat() if m.created_at else None,
            "read_at": m.read_at.isoformat() if m.read_at else None,
            "is_me": m.sender_id == current_user.id,
        })

    return {"property_id": property_id, "messages": result, "total": len(result)}


@router.get("/inbox")
def get_user_inbox(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Returns grouped conversation threads for the current user.
    """
    # Fetch all messages involving the current user
    messages = db.query(Message).filter(
        (Message.sender_id == current_user.id) | (Message.recipient_id == current_user.id)
    ).order_by(Message.created_at.desc()).all()

    threads = {}
    for m in messages:
        other_party_id = m.recipient_id if m.sender_id == current_user.id else m.sender_id
        thread_key = f"{m.property_id}_{other_party_id}"

        if thread_key not in threads:
            prop = db.query(Property).filter(Property.id == m.property_id).first()
            other_user = db.query(User).filter(User.id == other_party_id).first()

            threads[thread_key] = {
                "thread_key": thread_key,
                "property_id": m.property_id,
                "property_title": prop.title if prop else "Property",
                "property_image": prop.image if prop else "",
                "other_user_id": other_party_id,
                "other_user_name": other_user.username if other_user else "User",
                "last_message": m.body,
                "last_message_time": m.created_at.isoformat() if m.created_at else None,
                "unread": (m.recipient_id == current_user.id and m.read_at is None),
            }

    return {"threads": list(threads.values()), "total": len(threads)}


@router.patch("/{message_id}/read")
def mark_message_read(
    message_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Mark a message as read by the recipient."""
    msg = db.query(Message).filter(Message.id == message_id).first()
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")

    if msg.recipient_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Not authorized")

    if msg.read_at is None:
        msg.read_at = datetime.utcnow()
        db.commit()

    return {"status": "success", "message_id": message_id, "read_at": msg.read_at.isoformat()}
