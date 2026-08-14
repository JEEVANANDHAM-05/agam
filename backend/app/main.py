from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

from app.config import ALLOWED_ORIGINS
from app.routes import upload_routes, search_routes, property_routes, auth_routes, chat_routes, admin_routes, message_routes, document_routes
from app.database import engine, Base
from app.models import user, property, property_image, document, message, verification_flag
from app.db_sync import sync_database_schema

# ── Startup schema sync ────────────────────────────────────────────────────────
sync_database_schema()
Base.metadata.create_all(bind=engine)

import logging, threading

logger = logging.getLogger("agam.main")

def _warmup_ai_models():
    """Background thread to pre-load CLIP, BLIP, and YOLO models at server startup."""
    try:
        from app.services.clip_service import model
        from app.services.blip_service import BlipModelWrapper
        from app.services.object_detection import _yolo_model

        BlipModelWrapper.get_instance()
        logger.info("[Startup Warmup] CLIP, BLIP, and YOLO AI models successfully loaded into memory.")
    except Exception as e:
        logger.warning(f"[Startup Warmup] AI model warmup notice: {e}")


app = FastAPI(
    title="Agam AI Property Platform",
    description="AI-verified property listings with semantic search and due-diligence analysis.",
    version="2.0.0",
)


@app.on_event("startup")
def startup_event():
    # Pre-load AI models in background thread so POST /upload runs instantly
    threading.Thread(target=_warmup_ai_models, daemon=True).start()


# ── CORS Middleware ────────────────────────────────────────────────────────────
# Allow origins dynamically matching allowed list or local origins regex
# so preflight OPTIONS requests always succeed for dev ports (5500, 8000, 55939, etc.)
all_origins = list(set(ALLOWED_ORIGINS + [
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files ───────────────────────────────────────────────────────────────
# Property images — publicly accessible (intentional)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=UPLOAD_FOLDER), name="uploads")

# Secure documents — NOT mounted; served only through authenticated endpoints
SECURE_DOCS_FOLDER = "secure_docs"
os.makedirs(SECURE_DOCS_FOLDER, exist_ok=True)

# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(auth_routes.router)
app.include_router(upload_routes.router)
app.include_router(search_routes.router)
app.include_router(property_routes.router)
app.include_router(chat_routes.router)
app.include_router(admin_routes.router)
app.include_router(message_routes.router)
app.include_router(document_routes.router)

# ── Frontend serving ───────────────────────────────────────────────────────────
@app.get("/")
def serve_index():
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
    return FileResponse(os.path.join(frontend_path, "index.html"))

frontend_dir = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")