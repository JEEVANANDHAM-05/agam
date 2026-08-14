"""Phase 1: Add property_images, documents, messages tables; add status/timestamps to properties and users

Revision ID: 0001
Revises: 
Create Date: 2026-08-01

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.sql import text
from sqlalchemy.engine import reflection

revision = '0001'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    inspector = reflection.Inspector.from_engine(conn)
    existing_tables = set(inspector.get_table_names())

    # ── Create users if not existing ─────────────────────────────────────────
    if "users" not in existing_tables:
        op.create_table(
            "users",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("username", sa.String(), unique=True, index=True, nullable=False),
            sa.Column("email", sa.String(), unique=True, index=True, nullable=False),
            sa.Column("hashed_password", sa.String(), nullable=False),
            sa.Column("role", sa.String(), server_default="buyer"),
            sa.Column("status", sa.String(), server_default="active"),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        )
    else:
        user_cols = {c["name"] for c in inspector.get_columns("users")}
        with op.batch_alter_table("users") as batch_op:
            if "created_at" not in user_cols:
                batch_op.add_column(sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()))
            if "updated_at" not in user_cols:
                batch_op.add_column(sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()))
            if "status" not in user_cols:
                batch_op.add_column(sa.Column("status", sa.String(), server_default="active"))

    # ── Create properties if not existing ─────────────────────────────────────
    if "properties" not in existing_tables:
        op.create_table(
            "properties",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("property_id", sa.String(), unique=True, index=True),
            sa.Column("owner_id", sa.Integer(), sa.ForeignKey("users.id")),
            sa.Column("seller_id", sa.Integer(), sa.ForeignKey("users.id")),
            sa.Column("title", sa.String()),
            sa.Column("location", sa.String()),
            sa.Column("price", sa.String()),
            sa.Column("bhk", sa.String()),
            sa.Column("sqft", sa.String()),
            sa.Column("furnishing", sa.String()),
            sa.Column("status", sa.String(), server_default="published"),
            sa.Column("image", sa.String()),
            sa.Column("quality_score", sa.Float()),
            sa.Column("room_type", sa.String()),
            sa.Column("tags", sa.String(), server_default="[]"),
            sa.Column("detections", sa.String(), server_default="[]"),
            sa.Column("raw_quality", sa.String(), server_default="{}"),
            sa.Column("ai_verified", sa.Boolean(), server_default="0"),
            sa.Column("moderation_status", sa.String(), server_default="approved"),
            sa.Column("moderation_reason", sa.String(), server_default=""),
            sa.Column("report_count", sa.Integer(), server_default="0"),
            sa.Column("gallery", sa.String(), server_default="[]"),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("processed_at", sa.DateTime(timezone=True)),
        )
    else:
        prop_cols = {c["name"] for c in inspector.get_columns("properties")}
        with op.batch_alter_table("properties") as batch_op:
            if "seller_id" not in prop_cols:
                batch_op.add_column(sa.Column("seller_id", sa.Integer(), sa.ForeignKey("users.id")))
            if "status" not in prop_cols:
                batch_op.add_column(sa.Column("status", sa.String(), server_default="published"))
            if "updated_at" not in prop_cols:
                batch_op.add_column(sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()))

    # ── Create property_images ─────────────────────────────────────────────────
    if "property_images" not in existing_tables:
        op.create_table(
            "property_images",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("property_id", sa.Integer(), sa.ForeignKey("properties.id"), nullable=False, index=True),
            sa.Column("image_url", sa.String(), nullable=False),
            sa.Column("room_type", sa.String(), server_default="unclassified"),
            sa.Column("quality_score", sa.Float(), server_default="0.0"),
            sa.Column("tags", sa.String(), server_default="[]"),
            sa.Column("is_cover", sa.Boolean(), server_default="0"),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        )

    # ── Create documents ───────────────────────────────────────────────────────
    if "documents" not in existing_tables:
        op.create_table(
            "documents",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("property_id", sa.Integer(), sa.ForeignKey("properties.id"), nullable=False, index=True),
            sa.Column("uploaded_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False, index=True),
            sa.Column("doc_type", sa.String(), nullable=False, server_default="other"),
            sa.Column("file_path", sa.String(), nullable=False),
            sa.Column("original_filename", sa.String()),
            sa.Column("analysis_result", sa.String()),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        )

    # ── Create messages ────────────────────────────────────────────────────────
    if "messages" not in existing_tables:
        op.create_table(
            "messages",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("property_id", sa.Integer(), sa.ForeignKey("properties.id"), nullable=False, index=True),
            sa.Column("sender_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
            sa.Column("recipient_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
            sa.Column("body", sa.Text(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("read_at", sa.DateTime(timezone=True)),
        )

    # ── Migrate gallery JSON → property_images rows ───────────────────────────
    if "properties" in existing_tables:
        rows = conn.execute(text(
            "SELECT id, gallery, image, room_type, quality_score FROM properties WHERE gallery IS NOT NULL AND gallery != '[]'"
        )).fetchall()

        import json
        for row in rows:
            prop_id, gallery_json, cover_url, room_type, quality_score = row
            try:
                gallery = json.loads(gallery_json or "[]")
            except Exception:
                gallery = []

            for i, img in enumerate(gallery):
                url = img.get("url") if isinstance(img, dict) else img
                img_room = img.get("room", room_type or "unclassified") if isinstance(img, dict) else (room_type or "unclassified")
                img_quality = img.get("quality", quality_score or 0.0) if isinstance(img, dict) else (quality_score or 0.0)
                img_tags = json.dumps(img.get("tags", [])) if isinstance(img, dict) else "[]"
                is_cover = 1 if (url == cover_url) else 0
                if url:
                    conn.execute(text(
                        "INSERT INTO property_images (property_id, image_url, room_type, quality_score, tags, is_cover) "
                        "VALUES (:pid, :url, :room, :quality, :tags, :cover)"
                    ), {"pid": prop_id, "url": url, "room": img_room, "quality": img_quality,
                        "tags": img_tags, "cover": is_cover})


def downgrade() -> None:
    op.drop_table("messages")
    op.drop_table("documents")
    op.drop_table("property_images")
