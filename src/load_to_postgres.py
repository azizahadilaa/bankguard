import pandas as pd
from sqlalchemy import text
from src.db import get_engine

print("Membaca CSV...")
df = pd.read_csv("data/raw/credit_default.csv")
print("Baris terbaca:", len(df))

engine = get_engine()
print("Menulis ke PostgreSQL...")
df.to_sql("loans_raw", engine, if_exists="replace", index=False, chunksize=5000)

with engine.connect() as conn:
    n = conn.execute(text("SELECT COUNT(*) FROM loans_raw")).scalar()
print("Selesai. Jumlah baris di loans_raw:", n)