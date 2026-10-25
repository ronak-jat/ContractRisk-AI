"""Add contract_type and classification to documents

Revision ID: 001_add_classification
Revises: 
Create Date: 2026-10-25 02:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '001_add_classification'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('documents', sa.Column('contract_type', sa.String(), nullable=True))
    op.add_column('documents', sa.Column('classification', postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade():
    op.drop_column('documents', 'classification')
    op.drop_column('documents', 'contract_type')
