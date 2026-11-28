import numpy as np
import pandas as pd

PAY_COLS = [f"pay_{i}" for i in range(1, 7)]
BILL_COLS = [f"bill_amt{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"pay_amt{i}" for i in range(1, 7)]

# sex & marriage SENGAJA tidak dipakai model (isu fairness)
FEATURES = (
    ["limit_bal", "age", "education"] + PAY_COLS + BILL_COLS + PAYAMT_COLS
    + [f"util_{i}" for i in range(1, 7)] + ["util_avg"]
    + [f"pay_ratio_{i}" for i in range(1, 6)] + ["pay_ratio_avg"]
    + ["max_delay", "n_late", "bill_trend"]
)


def clean(df):
    df = df.copy()
    df["education"] = df["education"].replace({0: 4, 5: 4, 6: 4})
    df["marriage"] = df["marriage"].replace({0: 3})
    return df


def add_features(df):
    df = df.copy()
    lim = df["limit_bal"].replace(0, np.nan)
    for i in range(1, 7):
        df[f"util_{i}"] = (df[f"bill_amt{i}"] / lim).clip(0, 2)   # utilisasi limit
    df["util_avg"] = df[[f"util_{i}" for i in range(1, 7)]].mean(axis=1)
    # pembayaran bulan i melunasi tagihan bulan i+1 (bulan sebelumnya)
    for i in range(1, 6):
        prev_bill = df[f"bill_amt{i + 1}"].where(df[f"bill_amt{i + 1}"] > 0)
        df[f"pay_ratio_{i}"] = (df[f"pay_amt{i}"] / prev_bill).clip(0, 1.5).fillna(1.0)
    df["pay_ratio_avg"] = df[[f"pay_ratio_{i}" for i in range(1, 6)]].mean(axis=1)
    df["max_delay"] = df[PAY_COLS].max(axis=1)           # keterlambatan terparah
    df["n_late"] = (df[PAY_COLS] >= 1).sum(axis=1)       # berapa bulan telat
    df["bill_trend"] = ((df["bill_amt1"] - df["bill_amt6"]) / lim).clip(-2, 2)
    return df


def make_X(df):
    return add_features(clean(df))[FEATURES]