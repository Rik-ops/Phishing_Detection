# app/analytics.py
from sqlalchemy import text, create_engine, MetaData, Table, Column, Integer, String, DateTime, Text
import datetime
from app.config import DB_PATH
import os

# Ensure database directory exists
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# Create database engine
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
meta = MetaData()

# Define incidents table
incidents = Table(
    'incidents', meta,
    Column('id', Integer, primary_key=True, autoincrement=True),
    Column('timestamp', DateTime, default=datetime.datetime.utcnow),
    Column('content', Text),
    Column('source', String),
    Column('label', Integer),  # 1 = phishing, 0 = benign, -1 = unknown
    Column('notes', Text),
)

def init_db():
    """Create the incidents table if it doesn't exist."""
    meta.create_all(engine)

def log_incident(content, source='unknown', label=None, notes=None):
    """Insert a new incident record into the database."""
    with engine.connect() as conn:
        ins = incidents.insert().values(
            timestamp=datetime.datetime.utcnow(),
            content=content,
            source=source,
            label=label,
            notes=notes
        )
        conn.execute(ins)
        conn.commit()

def get_stats():
    """Return total, phishing, and benign incident counts."""
    with engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM incidents")).fetchone()[0]
        phish = conn.execute(text("SELECT COUNT(*) FROM incidents WHERE label=1")).fetchone()[0]
        benign = conn.execute(text("SELECT COUNT(*) FROM incidents WHERE label=0")).fetchone()[0]
    return {
        "total": int(total or 0),
        "phishing": int(phish or 0),
        "benign": int(benign or 0)
    }
