"""Phase 4: Add status, job_id, error_message columns to documents table

Revision ID: 0003
Revises: 0002
Create Date: 2026-08-12

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.engine import reflection

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    inspector = reflection.Inspector.from_engine(conn)
    existing_cols = {c["name"] for c in inspector.get_columns("documents")} if "documents" in inspector.get_table_names() else set()

    with op.batch_alter_table("documents") as batch_op:
        if "status" not in existing_cols:
            batch_op.add_column(sa.Column("status", sa.String(), server_default="pending", nullable=False))
        if "job_id" not in existing_cols:
            batch_op.add_column(sa.Column("job_id", sa.String(), nullable=True))
        if "error_message" not in existing_cols:
            batch_op.add_column(sa.Column("error_message", sa.String(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_column("error_message")
        batch_op.drop_column("job_id")
        batch_op.drop_column("status")
