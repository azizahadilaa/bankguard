import sys
import pandas as pd
from sqlalchemy import text
from src.db import get_engine

sql = open(sys.argv[1], encoding="utf-8").read()
statements = [s.strip() for s in sql.split(";") if s.strip()]

with get_engine().begin() as conn:
    for i, stmt in enumerate(statements, 1):
        result = conn.execute(text(stmt))
        title = stmt.splitlines()[0][:70]
        if result.returns_rows:
            df = pd.DataFrame(result.fetchall(), columns=list(result.keys()))
            print(f"\n=== [{i}] {title}")
            print(df.to_string(index=False))
        else:
            print(f"\n=== [{i}] OK: {title}")