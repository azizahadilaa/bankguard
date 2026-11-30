import numpy as np
import pandas as pd

PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50   # 600 poin = odds 50:1; +20 poin = odds 2x lebih baik
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)

BAND_EDGES = [0, 0.10, 0.20, 0.40, 0.60, 1.0]
BAND_LABELS = ["A - Sangat Rendah", "B - Rendah", "C - Sedang", "D - Tinggi", "E - Sangat Tinggi"]


def pd_to_score(p):
    p = np.clip(np.asarray(p, dtype=float), 0.001, 0.999)
    return np.round(OFFSET + FACTOR * np.log((1 - p) / p))


def pd_to_band(p):
    return pd.cut(p, bins=BAND_EDGES, labels=BAND_LABELS, include_lowest=True)