from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


def init_schema() -> None:
    sql = (Path(__file__).parent / "schema.sql").read_text()
    # The vector extension must exist before register_vector can run.
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(sql)
