import os
from sqlalchemy import create_engine
from sqlalchemy.engine import URL


def get_engine():
    url = URL.create(
        "postgresql+psycopg2",
        username="postgres",
        password=os.environ.get("PGPASSWORD", "GANTI_PASSWORDMU"),
        host="localhost", port=5432, database="bankguard",
    )
    return create_engine(url)