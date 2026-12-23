"""Initial schema: documents, document_chunks, interview_bookings.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import app.db.base

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("file_name", sa.String(length=255), nullable=False),
        sa.Column(
            "file_type",
            sa.Enum("pdf", "txt", name="file_type", native_enum=False, length=20, create_constraint=True),
            nullable=False,
        ),
        sa.Column("file_size", sa.BigInteger(), nullable=False),
        sa.Column("file_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "chunking_strategy",
            sa.Enum("fixed", "recursive", name="chunking_strategy", native_enum=False, length=20, create_constraint=True),
            nullable=False,
        ),
        sa.Column("chunk_size", sa.Integer(), nullable=False),
        sa.Column("chunk_overlap", sa.Integer(), nullable=False),
        sa.Column("total_chunks", sa.Integer(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column("embedding_model", sa.String(length=255), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "processing", "completed", "failed",
                name="document_status", native_enum=False, length=20, create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at", app.db.base.UTCDateTime(), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", app.db.base.UTCDateTime(), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("file_size > 0", name=op.f("ck_documents_file_size_positive")),
        sa.CheckConstraint("chunk_size > 0", name=op.f("ck_documents_chunk_size_positive")),
        sa.CheckConstraint(
            "chunk_overlap >= 0 AND chunk_overlap < chunk_size",
            name=op.f("ck_documents_chunk_overlap_valid"),
        ),
        sa.CheckConstraint(
            "total_chunks >= 0", name=op.f("ck_documents_total_chunks_non_negative")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
        sa.UniqueConstraint("file_hash", name=op.f("uq_documents_file_hash")),
    )
    op.create_index(op.f("ix_documents_status"), "documents", ["status"])

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("char_count", sa.Integer(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at", app.db.base.UTCDateTime(), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_document_chunks_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_chunks")),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_chunk_document_index"),
    )
    op.create_index(
        op.f("ix_document_chunks_document_id"), "document_chunks", ["document_id"]
    )

    op.create_table(
        "interview_bookings",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("full_name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=254), nullable=False),
        sa.Column("scheduled_at", app.db.base.UTCDateTime(), nullable=False),
        sa.Column("duration_minutes", sa.Integer(), nullable=False),
        sa.Column("timezone", sa.String(length=64), nullable=False),
        sa.Column(
            "status",
            sa.Enum("confirmed", "cancelled", name="booking_status", native_enum=False, length=20, create_constraint=True),
            nullable=False,
        ),
        sa.Column("session_id", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at", app.db.base.UTCDateTime(), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", app.db.base.UTCDateTime(), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_interview_bookings")),
    )
    op.create_index(
        "ix_bookings_email_scheduled", "interview_bookings", ["email", "scheduled_at"]
    )
    op.create_index(
        "uq_bookings_confirmed_slot",
        "interview_bookings",
        ["scheduled_at"],
        unique=True,
        postgresql_where=sa.text("status = 'confirmed'"),
        sqlite_where=sa.text("status = 'confirmed'"),
    )


def downgrade() -> None:
    op.drop_index("uq_bookings_confirmed_slot", table_name="interview_bookings")
    op.drop_index("ix_bookings_email_scheduled", table_name="interview_bookings")
    op.drop_table("interview_bookings")
    op.drop_index(op.f("ix_document_chunks_document_id"), table_name="document_chunks")
    op.drop_table("document_chunks")
    op.drop_index(op.f("ix_documents_status"), table_name="documents")
    op.drop_table("documents")
