"""Phase 1: Add style_tags column to property_images table

Revision ID: 0004
Revises: 0003
Create Date: 2026-08-12

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.engine import reflection

revision = '0004'
down_revision = '0003'
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    inspector = reflection.Inspector.from_engine(conn)
    existing_cols = {c["name"] for c in inspector.get_columns("property_images")} if "property_images" in inspector.get_table_names() else set()

    with op.batch_alter_table("property_images") as batch_op:
        if "style_tags" not in existing_cols:
            batch_op.add_column(sa.Column("style_tags", sa.String(), server_default="[]"))


def downgrade() -> None:
    with op.batch_alter_table("property_images") as batch_op:
        batch_op.drop_column("style_tags")
