"""Store versioned Rendexia compiled configs.

Revision ID: ab8f627d3e90
Revises: 7382d3120bcd
"""

import sqlalchemy as sa
from alembic import op

revision = "ab8f627d3e90"
down_revision = "7382d3120bcd"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "rendexia_compiled_configs",
        sa.Column(
            "workflow_id",
            sa.Integer(),
            sa.ForeignKey("workflows.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "organization_id",
            sa.Integer(),
            sa.ForeignKey("organizations.id"),
            nullable=False,
        ),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("checksum", sa.String(length=64), nullable=False),
        sa.Column("config", sa.JSON(), nullable=False),
    )
    op.create_index(
        "ix_rendexia_compiled_configs_organization_id",
        "rendexia_compiled_configs",
        ["organization_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_rendexia_compiled_configs_organization_id",
        table_name="rendexia_compiled_configs",
    )
    op.drop_table("rendexia_compiled_configs")
