"""Phase 2: Add property_image_captions table

Revision ID: 0005
Revises: 0004
Create Date: 2026-08-12

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.engine import reflection

revision = '0005'
down_revision = '0004'
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    inspector = reflection.Inspector.from_engine(conn)
    existing_tables = set(inspector.get_table_names())

    if "property_image_captions" not in existing_tables:
        op.create_table(
            "property_image_captions",
            sa.Column("id", sa.Integer(), primary_key=True, index=True),
            sa.Column("image_id", sa.Integer(), sa.ForeignKey("property_images.id"), index=True, nullable=False),
            sa.Column("caption_text", sa.String(), nullable=False),
            sa.Column("generated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        )


def downgrade() -> None:
    op.drop_table("property_image_captions")
