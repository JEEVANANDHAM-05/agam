from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from pydantic import BaseModel, field_validator
from app.dependencies import get_db, get_current_user
from app.models.user import User
from app.services.auth_service import verify_password, get_password_hash, create_access_token

router = APIRouter(prefix="/auth", tags=["Authentication"])

# ── Schemas ────────────────────────────────────────────────────────────────────

ALLOWED_SELF_ROLES = {"buyer", "seller"}


class UserCreate(BaseModel):
    username: str
    email: str
    password: str
    role: str = "buyer"

    @field_validator("role")
    @classmethod
    def role_must_be_public(cls, v: str) -> str:
        """Admin accounts cannot be self-registered via the public API."""
        v = v.lower().strip()
        if v not in ALLOWED_SELF_ROLES:
            raise ValueError(
                f"Role '{v}' is not allowed via public registration. "
                f"Allowed values: {sorted(ALLOWED_SELF_ROLES)}"
            )
        return v


class Token(BaseModel):
    access_token: str
    token_type: str
    role: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/register", response_model=Token)
def register(user_data: UserCreate, db: Session = Depends(get_db)):
    """Public registration — only 'buyer' or 'seller' roles allowed."""
    existing = db.query(User).filter(
        (User.username == user_data.username) | (User.email == user_data.email)
    ).first()
    if existing:
        raise HTTPException(status_code=400, detail="Username or email already registered")

    new_user = User(
        username=user_data.username,
        email=user_data.email,
        hashed_password=get_password_hash(user_data.password),
        role=user_data.role,
        status="active",
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    access_token = create_access_token({"sub": new_user.username, "role": new_user.role})
    return {"access_token": access_token, "token_type": "bearer", "role": new_user.role}


@router.post("/seed-admin", response_model=Token)
def seed_admin(user_data: UserCreate, db: Session = Depends(get_db)):
    """
    Creates the first admin account.
    Only works when NO admin account exists yet — subsequent calls are rejected.
    This endpoint is for first-time platform setup; disable it (or add IP whitelist)
    in production once the initial admin is created.
    """
    existing_admin = db.query(User).filter(User.role == "admin").first()
    if existing_admin:
        raise HTTPException(
            status_code=403,
            detail="An admin account already exists. Use the admin panel to manage users."
        )

    new_admin = User(
        username=user_data.username,
        email=user_data.email,
        hashed_password=get_password_hash(user_data.password),
        role="admin",
        status="active",
    )
    db.add(new_admin)
    db.commit()
    db.refresh(new_admin)

    access_token = create_access_token({"sub": new_admin.username, "role": "admin"})
    return {"access_token": access_token, "token_type": "bearer", "role": "admin"}


@router.post("/login", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """Login with username or email + password."""
    user = db.query(User).filter(
        (User.username == form_data.username) | (User.email == form_data.username)
    ).first()

    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if user.status == "suspended":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account has been suspended. Contact support.",
        )

    access_token = create_access_token({"sub": user.username, "role": user.role})
    return {"access_token": access_token, "token_type": "bearer", "role": user.role}


@router.get("/me")
def get_me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "username": current_user.username,
        "email": current_user.email,
        "role": current_user.role,
        "status": current_user.status,
    }
