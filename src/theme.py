import matplotlib.pyplot as plt
import seaborn as sns

COLORS = {
    "navy": "#0B2545", "blue": "#1D5FA8", "teal": "#1B998B",
    "amber": "#F4A259", "red": "#D1495B", "gray": "#5C6B7A",
    "light_gray": "#D9DEE4", "bg": "#F5F7FA",
}
# skala risiko: rendah -> tinggi (dipakai konsisten di semua grafik)
RISK_SCALE = ["#2A9D8F", "#8AB17D", "#E9C46A", "#F4A261", "#D1495B"]


def set_theme():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "axes.prop_cycle": plt.cycler(color=[
            COLORS["navy"], COLORS["teal"], COLORS["amber"], COLORS["red"], COLORS["gray"]]),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "figure.dpi": 120,
    })