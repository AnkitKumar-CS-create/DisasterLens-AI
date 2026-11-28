"""Create analyses and binary visualization artifacts."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001_analysis_history"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "analyses",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("severity", sa.String(32), nullable=False),
        sa.Column("runtime", sa.Float(), nullable=False),
        sa.Column("result", sa.JSON().with_variant(JSONB, "postgresql"), nullable=False),
    )
    op.create_index("ix_analyses_created_id", "analyses", ["created_at", "id"])
    op.create_table(
        "analysis_artifacts",
        sa.Column("analysis_id", sa.Uuid(), sa.ForeignKey("analyses.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("name", sa.String(48), primary_key=True),
        sa.Column("data", sa.LargeBinary(), nullable=False),
    )


def downgrade():
    op.drop_table("analysis_artifacts")
    op.drop_index("ix_analyses_created_id", table_name="analyses")
    op.drop_table("analyses")
