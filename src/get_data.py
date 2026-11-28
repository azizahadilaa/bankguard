from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

Path("data/raw").mkdir(parents=True, exist_ok=True)

ds = fetch_ucirepo(id=350)  # Default of Credit Card Clients
df = pd.concat([ds.data.features, ds.data.targets], axis=1)

rename = {"X1": "limit_bal", "X2": "sex", "X3": "education",
          "X4": "marriage", "X5": "age", "Y": "default_flag"}
rename.update({f"X{5 + i}": f"pay_{i}" for i in range(1, 7)})       # status bayar, 1 = bulan terakhir
rename.update({f"X{11 + i}": f"bill_amt{i}" for i in range(1, 7)})  # tagihan
rename.update({f"X{17 + i}": f"pay_amt{i}" for i in range(1, 7)})   # jumlah pembayaran
df = df.rename(columns=rename)
df.insert(0, "client_id", range(1, len(df) + 1))

print(df.shape)                    # harus (30000, 25)
print(df["default_flag"].mean())   # sekitar 0.2212
df.to_csv("data/raw/credit_default.csv", index=False)