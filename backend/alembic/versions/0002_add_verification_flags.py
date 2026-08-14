"""Phase 2: Add property_verification_flags table

Revision ID: 0002
Revises: 0001
Create Date: 2026-08-12

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.engine import reflection

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    inspector = reflection.Inspector.from_engine(conn)
    existing_tables = set(inspector.get_table_names())

    if "property_verification_flags" not in existing_tables:
        op.create_table(
            "property_verification_flags",
            sa.Column("id", sa.Integer(), primary_key=True, index=True),
            sa.Column("property_id", sa.Integer(), sa.ForeignKey("properties.id"), index=True, nullable=False),
            sa.Column("flag_type", sa.String(), nullable=False),
            sa.Column("severity", sa.String(), nullable=False, server_default="medium"),
            sa.Column("explanation", sa.String(), nullable=False),
            sa.Column("resolved", sa.Boolean(), server_default=sa.text("0"), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("property_verification_flags")
