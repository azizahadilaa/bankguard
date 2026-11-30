import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

from src.features import make_X
from src.scoring import BAND_EDGES, BAND_LABELS, pd_to_band, pd_to_score
from src.theme import COLORS, RISK_SCALE

st.set_page_config(page_title="BankGuard | Credit Risk Intelligence", page_icon="🛡️", layout="wide")

BAND_COLORS = dict(zip(BAND_LABELS, RISK_SCALE))
LGD_BASE = 0.45

# ====================== STYLE ======================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Sora:wght@600;700;800&display=swap');
:root{
  --navy:#0B2545; --blue:#1D5FA8; --teal:#1B998B; --amber:#F4A259; --red:#D1495B;
  --bg:#E9EEF6; --card:#EEF2F8; --muted:#5C6B7A;
  --raise:8px 8px 18px rgba(163,177,198,.55), -6px -6px 16px rgba(255,255,255,.95);
  --inset:inset 4px 4px 9px rgba(163,177,198,.5), inset -4px -4px 9px rgba(255,255,255,.95);
}
.stApp{background:var(--bg);}
html, body, .stApp, [data-testid="stMarkdownContainer"], label, p, input, textarea, button{font-family:'Plus Jakarta Sans',sans-serif !important;}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"]{visibility:hidden; height:0;}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.4rem; max-width:1250px;}

/* ---------- HERO ---------- */
.hero{position:relative; overflow:hidden; border-radius:30px; padding:2.4rem 2.8rem 2.2rem; margin-bottom:1.4rem;
  background:radial-gradient(900px 380px at 8% -10%, rgba(29,95,168,.95), transparent 62%),
             radial-gradient(700px 360px at 100% 110%, rgba(27,153,139,.55), transparent 60%),
             linear-gradient(135deg,#0B2545 0%,#10315f 100%);
  box-shadow:0 26px 50px rgba(11,37,69,.35), inset 0 1px 0 rgba(255,255,255,.22);}
.hero::before{content:""; position:absolute; inset:0 0 55% 0; pointer-events:none;
  background:linear-gradient(180deg, rgba(255,255,255,.14), rgba(255,255,255,0));}
.hero-badge{display:inline-block; padding:.35rem .9rem; border-radius:999px; font-size:.72rem; letter-spacing:.18em; font-weight:700;
  color:#BFE9E2; background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.18);}
.glossy{font-family:'Sora',sans-serif !important; font-weight:800; font-size:clamp(2.8rem,6.2vw,4.8rem); letter-spacing:-.02em;
  line-height:1.05; margin:.7rem 0 .4rem; padding:0;
  background:linear-gradient(110deg, transparent 38%, rgba(255,255,255,.95) 50%, transparent 62%),
             linear-gradient(180deg,#ffffff 0%,#d6e9ff 36%,#86b9ff 49%,#2f74d6 52%,#69d6c6 100%);
  background-size:260% 100%, 100% 100%; background-repeat:no-repeat; background-position:200% 0, 0 0;
  -webkit-background-clip:text; background-clip:text; color:transparent; -webkit-text-fill-color:transparent;
  filter:drop-shadow(0 1px 0 #1b4f95) drop-shadow(0 3px 0 #123a73) drop-shadow(0 5px 0 #0d2c58) drop-shadow(0 14px 16px rgba(0,0,0,.45));
  animation:shine 6s ease-in-out infinite;}
@keyframes shine{0%,35%{background-position:200% 0, 0 0} 75%,100%{background-position:-120% 0, 0 0}}
.hero-sub{color:#CFE0F5; font-size:1.05rem; max-width:780px; margin:.2rem 0 1rem;}
.chip{display:inline-block; margin:.2rem .35rem .2rem 0; padding:.3rem .8rem; border-radius:999px; font-size:.8rem; font-weight:600;
  color:#E8F1FF; background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.16);}

/* ---------- KPI ---------- */
.kpi-grid{display:grid; grid-template-columns:repeat(4,1fr); gap:1.1rem; margin:0 0 1.6rem;}
@media (max-width:1000px){.kpi-grid{grid-template-columns:repeat(2,1fr);}}
@media (max-width:560px){.kpi-grid{grid-template-columns:1fr;}}
.kpi{position:relative; border-radius:22px; padding:1.1rem 1.3rem 1.1rem 1.5rem; overflow:hidden;
  background:linear-gradient(145deg,#ffffff,#e8edf5); box-shadow:var(--raise);}
.kpi::before{content:""; position:absolute; left:0; top:14px; bottom:14px; width:5px; border-radius:0 6px 6px 0; background:var(--accent);}
.kpi-label{font-size:.76rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--muted);}
.kpi-value{font-family:'Sora',sans-serif; font-weight:700; font-size:1.6rem; color:var(--navy); margin:.25rem 0 .1rem; line-height:1.2;}
.kpi-sub{font-size:.82rem; color:var(--muted);}

/* ---------- TABS ---------- */
.stTabs [data-baseweb="tab-list"]{gap:.6rem; background:transparent; padding:.4rem .2rem .9rem; flex-wrap:wrap;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{display:none;}
.stTabs button[data-baseweb="tab"]{height:auto; padding:.65rem 1.4rem; border-radius:999px; border:none; color:var(--navy);
  background:linear-gradient(145deg,#ffffff,#e8edf5); box-shadow:var(--raise);}
.stTabs button[data-baseweb="tab"] p{font-weight:600; font-size:.95rem; color:inherit;}
.stTabs button[aria-selected="true"]{background:linear-gradient(135deg,#1D5FA8,#1B998B); color:#ffffff;
  box-shadow:0 10px 22px rgba(29,95,168,.35), inset 0 1px 0 rgba(255,255,255,.35);}

/* ---------- KOMPONEN ---------- */
[data-testid="stPlotlyChart"]{background:linear-gradient(145deg,#ffffff,#eef2f8); border-radius:22px; padding:.6rem .8rem; box-shadow:var(--raise);}
[data-testid="stDataFrame"]{border-radius:18px; overflow:hidden; box-shadow:var(--raise);}
[data-testid="stImage"] img{border-radius:18px; box-shadow:var(--raise);}
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div{border-radius:14px !important; border:none !important; background:var(--card) !important;}
div[data-baseweb="input"], div[data-baseweb="select"] > div{box-shadow:var(--inset);}
.stButton > button{border:none; border-radius:14px; padding:.55rem 1.1rem; font-weight:600; color:var(--navy);
  background:linear-gradient(145deg,#ffffff,#e6ecf5); box-shadow:var(--raise); transition:transform .15s ease, box-shadow .15s ease;}
.stButton > button:hover{transform:translateY(-2px); color:var(--blue); box-shadow:10px 12px 22px rgba(163,177,198,.6), -6px -6px 16px rgba(255,255,255,.95);}
.stButton > button:active{transform:translateY(0); box-shadow:var(--inset);}
.sec-title{font-family:'Sora',sans-serif; font-weight:700; font-size:1.25rem; color:var(--navy); margin:.3rem 0 .1rem;}
.sec-sub{color:var(--muted); font-size:.92rem; margin:0 0 .8rem;}
.result{border-radius:22px; padding:1.2rem 1.4rem; margin-top:.4rem; background:linear-gradient(145deg,#ffffff,#e9eef6); box-shadow:var(--raise);}
.result-row{display:grid; grid-template-columns:repeat(2,1fr); gap:1rem 1.2rem;}
.mini-label{font-size:.74rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); margin-bottom:.25rem;}
.mini-value{font-family:'Sora',sans-serif; font-weight:700; font-size:1.7rem; color:var(--navy); line-height:1.2;}
.mini-value.sm{font-size:1.15rem;}
.badge{display:inline-block; padding:.4rem .95rem; border-radius:999px; font-weight:700; font-size:.9rem;
  box-shadow:0 6px 14px rgba(11,37,69,.18), inset 0 1px 0 rgba(255,255,255,.4);}
.note{margin-top:.9rem; padding:.7rem .9rem; border-radius:14px; background:var(--card); box-shadow:var(--inset); font-size:.9rem; color:var(--navy);}
.steps{display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin:.2rem 0 1.4rem;}
@media (max-width:900px){.steps{grid-template-columns:repeat(2,1fr);}}
.step{border-radius:20px; padding:1rem 1.1rem; background:linear-gradient(145deg,#ffffff,#e9eef6); box-shadow:var(--raise);}
.step-no{display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px; border-radius:50%; font-weight:700; font-size:.85rem;
  color:#fff; background:linear-gradient(135deg,#1D5FA8,#1B998B); box-shadow:0 5px 10px rgba(29,95,168,.3);}
.step-t{font-weight:700; color:var(--navy); margin:.5rem 0 .15rem;}
.step-d{font-size:.84rem; color:var(--muted);}
.footer{text-align:center; color:var(--muted); font-size:.82rem; margin:2rem 0 .5rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ====================== HELPER ======================
def fmt_int(x):
    return f"{x:,.0f}".replace(",", ".")


def fmt_dec(x, d=1):
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_pct(x, d=1):
    return fmt_dec(x * 100, d) + "%"


def fmt_money(x):
    if abs(x) >= 1e9:
        return f"{fmt_dec(x / 1e9, 2)} miliar"
    if abs(x) >= 1e6:
        return f"{fmt_dec(x / 1e6, 1)} juta"
    return fmt_int(x)


FEATURE_LABELS = {
    "limit_bal": "Limit kredit", "age": "Usia", "education": "Pendidikan",
    "util_avg": "Rata-rata utilisasi limit", "pay_ratio_avg": "Rata-rata rasio pembayaran",
    "max_delay": "Keterlambatan terparah", "n_late": "Jumlah bulan telat", "bill_trend": "Tren tagihan",
}
BASE_LABELS = {"pay": "Status bayar", "bill_amt": "Tagihan", "pay_amt": "Pembayaran",
               "util": "Utilisasi limit", "pay_ratio": "Rasio bayar"}


def feat_label(name):
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    m = re.match(r"^(pay_amt|pay_ratio|bill_amt|pay|util)_?(\d)$", name)
    if m:
        k = int(m.group(2))
        when = "bulan terakhir" if k == 1 else f"{k - 1} bln lalu"
        return f"{BASE_LABELS[m.group(1)]} ({when})"
    return name


def pay_opt(v):
    return {-2: "-2 · tanpa pemakaian", -1: "-1 · lunas", 0: "0 · revolving"}.get(v, f"{v} · telat {v} bln")


def style_fig(fig, height=360):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Plus Jakarta Sans, sans-serif", color=COLORS["navy"]),
                      margin=dict(l=10, r=10, t=55, b=10), height=height,
                      title=dict(font=dict(size=16, family="Sora, sans-serif")))
    try:
        fig.update_traces(marker=dict(cornerradius=8))
    except Exception:
        pass
    return fig


def kpi_cards(items):
    html = '<div class="kpi-grid">' + "".join(
        f'<div class="kpi" style="--accent:{c}"><div class="kpi-label">{l}</div>'
        f'<div class="kpi-value">{v}</div><div class="kpi-sub">{s}</div></div>'
        for l, v, s, c in items) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="sec-title">{title}</div><div class="sec-sub">{sub}</div>', unsafe_allow_html=True)


@st.cache_data
def load_portfolio():
    return pd.read_csv(ROOT / "data/processed/portfolio_scored.csv")


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "models/pd_model.joblib")
    return model, shap.TreeExplainer(model)


pf = load_portfolio()
model, explainer = load_model()

# ====================== HERO + KPI ======================
st.markdown(
    '<div class="hero"><span class="hero-badge">CREDIT RISK INTELLIGENCE</span>'
    '<div class="glossy">BankGuard</div>'
    '<div class="hero-sub">Memprediksi risiko gagal bayar, menerjemahkannya menjadi skor kredit, '
    'lalu menghitung potensi kerugian seluruh portofolio pinjaman.</div>'
    '<span class="chip">XGBoost</span><span class="chip">SHAP</span><span class="chip">PostgreSQL</span>'
    '<span class="chip">Expected Loss</span><span class="chip">Stress Test</span></div>',
    unsafe_allow_html=True)

total_ead, total_el = pf["ead"].sum(), pf["el"].sum()
kpi_cards([
    ("Nasabah dianalisis", fmt_int(len(pf)), "data kartu kredit UCI (Taiwan, 2005)", COLORS["blue"]),
    ("Default rate aktual", fmt_pct(pf["default_flag"].mean()), "gagal bayar bulan berikutnya", COLORS["red"]),
    ("Total eksposur", f"NT$ {fmt_money(total_ead)}", "berdasarkan tagihan terakhir (EAD)", COLORS["teal"]),
    ("Expected loss", f"NT$ {fmt_money(total_el)}", f"{fmt_pct(total_el / total_ead)} dari eksposur (LGD 45%)", COLORS["amber"]),
])

tab_sim, tab_port, tab_seg, tab_model = st.tabs(["Simulasi Skor", "Portofolio", "Segmen", "Tentang Model"])

# ====================== TAB 1: SIMULASI ======================
DEFAULTS = dict(limit=150000, age=35, edu=2, p0=0, p1=0, p2=0, p3=0, p4=0, p5=0, bill=50000, pay=5000)
PRESETS = {
    "Nasabah lancar": dict(limit=250000, age=38, edu=2, p0=-1, p1=-1, p2=0, p3=-1, p4=0, p5=0, bill=30000, pay=30000),
    "Mulai menunggak": dict(limit=120000, age=29, edu=2, p0=1, p1=0, p2=0, p3=0, p4=0, p5=0, bill=90000, pay=4000),
    "Berisiko tinggi": dict(limit=30000, age=26, edu=3, p0=3, p1=2, p2=2, p3=1, p4=0, p5=0, bill=29000, pay=0),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


ACTIONS = {
    "A - Sangat Rendah": ("Setujui", "Risiko sangat rendah. Layak diproses otomatis."),
    "B - Rendah": ("Setujui", "Risiko rendah. Layak disetujui dengan pemantauan rutin."),
    "C - Sedang": ("Tinjau manual", "Risiko sedang. Disarankan ditinjau analis kredit sebelum diputuskan."),
    "D - Tinggi": ("Tolak / mitigasi", "Risiko tinggi. Pertimbangkan limit kecil, jaminan, atau penolakan."),
    "E - Sangat Tinggi": ("Tolak", "Risiko sangat tinggi. Peluang gagal bayar jauh di atas rata-rata portofolio."),
}

with tab_sim:
    section("Simulasi skor satu nasabah",
            "Ubah data nasabah di kiri, hasil di kanan langsung berubah. Atau pilih contoh cepat.")
    pc = st.columns(len(PRESETS) + 1)
    pc[0].markdown('<div class="mini-label" style="padding-top:.7rem">Contoh cepat</div>', unsafe_allow_html=True)
    for i, name in enumerate(PRESETS):
        pc[i + 1].button(name, key=f"preset_{i}", on_click=apply_preset, args=(name,), use_container_width=True)

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        a, b, c = st.columns(3)
        a.number_input("Limit kredit (NT$)", 10000, 1000000, step=10000, key="limit")
        b.slider("Usia", 21, 75, key="age")
        c.selectbox("Pendidikan", [1, 2, 3, 4], key="edu",
                    format_func=lambda x: {1: "Pascasarjana", 2: "Universitas", 3: "SMA", 4: "Lainnya"}[x])
        st.markdown('<div class="mini-label" style="margin-top:.6rem">Status pembayaran 6 bulan terakhir</div>',
                    unsafe_allow_html=True)
        options = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
        for r in range(2):
            cols = st.columns(3)
            for j in range(3):
                i = r * 3 + j
                cols[j].selectbox("Bulan terakhir" if i == 0 else f"{i} bulan lalu", options,
                                  key=f"p{i}", format_func=pay_opt)
        d, e = st.columns(2)
        d.number_input("Rata-rata tagihan bulanan (NT$)", 0, 1000000, step=5000, key="bill")
        e.number_input("Rata-rata pembayaran bulanan (NT$)", 0, 1000000, step=1000, key="pay")

    ss = st.session_state
    row = {"client_id": 0, "limit_bal": ss["limit"], "sex": 1, "education": ss["edu"], "marriage": 1, "age": ss["age"]}
    for i in range(1, 7):
        row[f"pay_{i}"] = ss[f"p{i - 1}"]
        row[f"bill_amt{i}"] = ss["bill"]
        row[f"pay_amt{i}"] = ss["pay"]
    X_new = make_X(pd.DataFrame([row]))
    p = float(model.predict_proba(X_new)[:, 1][0])
    score = int(pd_to_score([p])[0])
    band = str(pd_to_band(np.array([p]))[0])
    action, note = ACTIONS[band]
    bcolor = BAND_COLORS[band]
    tcolor = COLORS["navy"] if band.startswith(("B", "C")) else "#ffffff"
    el_one = p * LGD_BASE * ss["bill"]

    with right:
        steps = [{"range": [BAND_EDGES[i] * 100, BAND_EDGES[i + 1] * 100], "color": RISK_SCALE[i]} for i in range(5)]
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44, "family": "Sora", "color": COLORS["navy"]}},
            title={"text": "Probability of Default", "font": {"size": 14, "color": COLORS["gray"]}},
            gauge={"axis": {"range": [0, 100], "tickvals": [0, 10, 20, 40, 60, 100]},
                   "bar": {"color": COLORS["navy"], "thickness": 0.3}, "bgcolor": "white", "borderwidth": 0,
                   "steps": steps}))
        g.update_layout(height=250, margin=dict(l=25, r=25, t=45, b=0), paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Plus Jakarta Sans, sans-serif"))
        st.plotly_chart(g)
        st.markdown(
            f'<div class="result"><div class="result-row">'
            f'<div><div class="mini-label">Skor kredit</div><div class="mini-value">{score}</div></div>'
            f'<div><div class="mini-label">Band risiko</div>'
            f'<span class="badge" style="background:{bcolor};color:{tcolor}">{band}</span></div>'
            f'<div><div class="mini-label">Rekomendasi</div><div class="mini-value sm">{action}</div></div>'
            f'<div><div class="mini-label">Expected loss eksposur ini</div>'
            f'<div class="mini-value sm">NT$ {fmt_int(el_one)}</div></div></div>'
            f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


    sv = explainer(X_new)[0]
    contrib = pd.DataFrame({"fitur": [feat_label(c) for c in X_new.columns], "dampak": sv.values})
    top = contrib.reindex(contrib["dampak"].abs().sort_values(ascending=False).index).head(7).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["dampak"], y=top["fitur"], orientation="h",
        marker_color=[COLORS["red"] if v > 0 else COLORS["teal"] for v in top["dampak"]],
        text=[f"{v:+.2f}" for v in top["dampak"]], textposition="outside", cliponaxis=False))
    fig.update_layout(title="Apa yang mendorong skor ini? (merah menaikkan risiko, hijau menurunkan)",
                      xaxis_title="Dampak terhadap risiko (log-odds, dari SHAP)")
    st.plotly_chart(style_fig(fig, 380))
    st.caption("Tagihan dan pembayaran 6 bulan diisi dengan nilai rata-rata (penyederhanaan). "
               "Alat ini untuk pembelajaran, bukan keputusan kredit nyata.")

# ====================== TAB 2: PORTOFOLIO ======================
with tab_port:
    section("Kondisi portofolio per band risiko",
            "Nasabah dikelompokkan ke 5 band berdasarkan probabilitas gagal bayar (PD) hasil model.")
    band_df = (pf.groupby("risk_band")
                 .agg(nasabah=("pd", "size"), pd_rata2=("pd", "mean"), default_aktual=("default_flag", "mean"),
                      ead=("ead", "sum"), el=("el", "sum"))
                 .reindex(BAND_LABELS).reset_index())
    c1, c2 = st.columns(2)
    f1 = px.bar(band_df, x="risk_band", y="nasabah", color="risk_band", color_discrete_map=BAND_COLORS,
                title="Jumlah nasabah per band")
    c1.plotly_chart(style_fig(f1.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)))
    f2 = px.bar(band_df, x="risk_band", y="el", color="risk_band", color_discrete_map=BAND_COLORS,
                title="Expected loss per band (NT$)")
    c2.plotly_chart(style_fig(f2.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)))

    show = band_df.rename(columns={"risk_band": "Band", "nasabah": "Nasabah", "pd_rata2": "PD prediksi",
                                   "default_aktual": "Default aktual", "ead": "Eksposur (NT$)", "el": "Expected loss (NT$)"})
    st.dataframe(show.style.format({"Nasabah": fmt_int, "PD prediksi": fmt_pct, "Default aktual": fmt_pct,
                                    "Eksposur (NT$)": fmt_int, "Expected loss (NT$)": fmt_int}), hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section("Stress test interaktif",
            "Geser untuk melihat seberapa besar expected loss naik jika kualitas kredit memburuk.")
    s1, s2 = st.columns(2)
    mult = s1.slider("Kenaikan PD (pengali)", 0.5, 2.0, 1.0, 0.1, key="st_mult", format="%.1fx")
    lgd = s2.slider("LGD / persentase kerugian jika gagal bayar (%)", 20, 80, 45, 5, key="st_lgd")
    scen = float((np.clip(pf["pd"] * mult, 0, 1) * (lgd / 100) * pf["ead"]).sum())
    delta = scen / total_el - 1
    srt = pf["el"].sort_values(ascending=False)
    top10 = srt.head(int(len(srt) * 0.10)).sum() / srt.sum()
    kpi_cards([
        ("EL dasar", f"NT$ {fmt_money(total_el)}", "PD model, LGD 45%", COLORS["gray"]),
        ("EL skenario", f"NT$ {fmt_money(scen)}", f"{fmt_pct(scen / total_ead)} dari eksposur", COLORS["amber"]),
        ("Perubahan", f"{delta * 100:+.1f}%".replace(".", ","), "dibanding kondisi dasar", COLORS["red"] if delta > 0 else COLORS["teal"]),
        ("Konsentrasi risiko", fmt_pct(top10), "EL dari 10% nasabah terburuk", COLORS["blue"]),
    ])

# ====================== TAB 3: SEGMEN ======================
with tab_seg:
    section("Segmen mana yang paling berisiko?", "Bandingkan default rate aktual dengan prediksi model per kelompok nasabah.")
    SEG = {"age_band": "Kelompok usia", "limit_band": "Band limit kredit", "education_label": "Pendidikan"}
    seg = st.selectbox("Kelompokkan berdasarkan", list(SEG), format_func=lambda k: SEG[k], key="seg")
    g = (pf.groupby(seg)
           .agg(nasabah=("pd", "size"), default_aktual=("default_flag", "mean"), pd_rata2=("pd", "mean"), el=("el", "sum"))
           .reset_index())
    g["porsi_el"] = g["el"] / g["el"].sum()
    c1, c2 = st.columns(2)
    f3 = px.bar(g, x=seg, y=["default_aktual", "pd_rata2"], barmode="group", title="Default rate aktual vs PD prediksi",
                color_discrete_sequence=[COLORS["navy"], COLORS["amber"]],
                labels={"value": "", "variable": "", seg: ""})
    c1.plotly_chart(style_fig(f3.update_yaxes(tickformat=".0%").update_layout(legend=dict(orientation="h", y=-0.2))))
    f4 = px.bar(g, x=seg, y="porsi_el", title="Kontribusi terhadap total expected loss",
                color_discrete_sequence=[COLORS["blue"]], labels={"porsi_el": "", seg: ""})
    c2.plotly_chart(style_fig(f4.update_yaxes(tickformat=".0%")))
    out = g.rename(columns={seg: SEG[seg], "nasabah": "Nasabah", "default_aktual": "Default aktual",
                            "pd_rata2": "PD prediksi", "el": "Expected loss (NT$)", "porsi_el": "Porsi EL"})
    st.dataframe(out.style.format({"Nasabah": fmt_int, "Default aktual": fmt_pct, "PD prediksi": fmt_pct,
                                   "Expected loss (NT$)": fmt_int, "Porsi EL": fmt_pct}), hide_index=True)
    st.caption("Segmen dengan porsi expected loss besar belum tentu paling berisiko per nasabah; "
               "bisa juga karena jumlah nasabahnya banyak.")

# ====================== TAB 4: MODEL ======================
with tab_model:
    section("Cara kerja singkat", "Dari data mentah sampai keputusan, dalam empat langkah.")
    st.markdown(
        '<div class="steps">'
        '<div class="step"><span class="step-no">1</span><div class="step-t">Data</div>'
        '<div class="step-d">30.000 nasabah kartu kredit, riwayat bayar dan tagihan 6 bulan.</div></div>'
        '<div class="step"><span class="step-no">2</span><div class="step-t">Fitur</div>'
        '<div class="step-d">Utilisasi limit, rasio pembayaran, jumlah dan lama keterlambatan.</div></div>'
        '<div class="step"><span class="step-no">3</span><div class="step-t">Model</div>'
        '<div class="step-d">XGBoost memprediksi peluang gagal bayar (PD), dijelaskan dengan SHAP.</div></div>'
        '<div class="step"><span class="step-no">4</span><div class="step-t">Keputusan</div>'
        '<div class="step-d">PD menjadi skor, band risiko, dan expected loss = PD x LGD x EAD.</div></div>'
        '</div>', unsafe_allow_html=True)

    metrics = json.load(open(ROOT / "models/metrics.json"))
    kpi_cards([
        ("AUC (data uji)", fmt_dec(metrics["test_auc"], 3), "kemampuan memeringkat risiko", COLORS["blue"]),
        ("Gini", fmt_dec(metrics["gini"], 3), "2 x AUC - 1", COLORS["teal"]),
        ("Default rate data", fmt_pct(metrics["default_rate"]), "proporsi gagal bayar", COLORS["red"]),
        ("Jumlah data", fmt_int(metrics["n_clients"]), "nasabah", COLORS["gray"]),
    ])
    cmp_df = pd.read_csv(ROOT / "models/model_comparison.csv")
    num_cols = [c for c in cmp_df.columns if c != "Model"]
    st.dataframe(cmp_df.style.format({c: "{:.3f}" for c in num_cols}), hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    imgs = [("calibration.png", "Kurva kalibrasi: PD prediksi vs kenyataan"),
            ("roc_models.png", "Kurva ROC: perbandingan model"),
            ("shap_beeswarm.png", "SHAP: faktor yang memengaruhi risiko")]
    avail = [(f, c) for f, c in imgs if (ROOT / "reports/figures" / f).exists()]
    for i in range(0, len(avail), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, avail[i:i + 2]):
            col.image(str(ROOT / "reports/figures" / f), caption=cap)

    st.markdown(
        '<div class="note" style="margin-top:1rem"><b>Keterbatasan:</b> data kartu kredit Taiwan 2005, bukan portofolio '
        'bank Indonesia; LGD 45% adalah asumsi; sex dan marriage tidak dipakai model; tidak untuk keputusan kredit nyata.</div>',
        unsafe_allow_html=True)

st.markdown('<div class="footer">BankGuard · Proyek pembelajaran · Data: UCI Default of Credit Card Clients '
            '(Yeh, 2009), CC BY 4.0</div>', unsafe_allow_html=True)