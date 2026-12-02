"""add conversation event stream

Revision ID: f4b273e0c138
Revises: "e1c689d5a926"
Create Date: 2026-12-01 00:21:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "f4b273e0c138"
down_revision = "e1c689d5a926"
branch_labels = None
depends_on = None

_MESSAGE_COLUMNS = ("seq", "surface", "shadowed_by", "meta_json")


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("ws_messages")}

    if "seq" not in columns:
        op.add_column("ws_messages", sa.Column("seq", sa.BigInteger(), nullable=True))
        # No production data exists yet (replan decision #1): backfill by
        # creation order so the NOT NULL + unique index below are safe.
        op.execute(
            """
            with ordered as (
                select message_id,
                       row_number() over (
                           partition by conversation_id
                           order by created_at, message_id
                       ) as rn
                from ws_messages
            )
            update ws_messages as m
            set seq = ordered.rn
            from ordered
            where ordered.message_id = m.message_id
            """
        )
        op.alter_column("ws_messages", "seq", nullable=False)

    if "surface" not in columns:
        op.add_column(
            "ws_messages",
            sa.Column("surface", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        )
    if "shadowed_by" not in columns:
        op.add_column("ws_messages", sa.Column("shadowed_by", sa.Text(), nullable=True))
    if "meta_json" not in columns:
        op.add_column(
            "ws_messages",
            sa.Column("meta_json", sa.Text(), nullable=False, server_default=sa.text("'{}'")),
        )

    op.execute("create unique index if not exists ux_ws_messages_seq on ws_messages (conversation_id, seq)")

    op.create_table(
        "ws_conversation_compactions",
        sa.Column("compaction_id", sa.Text(), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.Text(),
            sa.ForeignKey("ws_conversations.conversation_id"),
            nullable=False,
        ),
        sa.Column("summary_memory_id", sa.Text(), nullable=True),
        sa.Column("shadowed_from_seq", sa.BigInteger(), nullable=True),
        sa.Column("shadowed_to_seq", sa.BigInteger(), nullable=True),
        sa.Column("shadowed_seqs_json", sa.Text(), nullable=False, server_default=sa.text("'[]'")),
        sa.Column("token_before", sa.Integer(), nullable=True),
        sa.Column("token_after", sa.Integer(), nullable=True),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("strategy_version", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("started_at", sa.Text(), nullable=False),
        sa.Column("ended_at", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("ws_conversation_compactions")
    op.execute("drop index if exists ux_ws_messages_seq")
    op.drop_column("ws_messages", "meta_json")
    op.drop_column("ws_messages", "shadowed_by")
    op.drop_column("ws_messages", "surface")
    op.drop_column("ws_messages", "seq")
