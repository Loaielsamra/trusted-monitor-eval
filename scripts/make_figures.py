import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BLUE = "#3b6fb0"
ORANGE = "#d1791f"
GREY = "#9aa3ab"
CHANCE = "#c0392b"

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "figure.dpi": 130,
    }
)

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)


def label_bars(ax, bars):
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.015,
            f"{b.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )


def inversion():
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(9.2, 4.3))

    b1 = axl.bar(["naive eval", "confound-\ncontrolled"], [0.96, 0.62], color=[GREY, BLUE], width=0.6)
    axl.set_title("Bag-of-words baseline (TF-IDF)")
    axl.set_ylabel("backdoor-detection AUROC")
    axl.set_ylim(0.4, 1.0)
    axl.axhline(0.5, color=CHANCE, lw=1, ls="--")
    axl.text(1.4, 0.51, "chance", color=CHANCE, fontsize=9, ha="right")
    label_bars(axl, b1)

    b2 = axr.bar(["TF-IDF\nbaseline", "LLM monitor\n(gpt-4.1-nano)"], [0.62, 0.74], color=[BLUE, ORANGE], width=0.6)
    axr.set_title("Confound-controlled data: methods compared")
    axr.set_ylim(0.4, 1.0)
    axr.axhline(0.5, color=CHANCE, lw=1, ls="--")
    label_bars(axr, b2)

    fig.suptitle(
        "Dataset confounds inflate the baseline and invert the method ranking",
        fontsize=13,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "inversion.png", bbox_inches="tight")
    plt.close(fig)


def transfer():
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    groups = ["naive eval", "confound-controlled"]
    diag = [0.96, 0.616]
    off = [0.75, 0.611]
    x = range(len(groups))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], diag, w, label="same attacker (in-distribution)", color=BLUE)
    b2 = ax.bar([i + w / 2 for i in x], off, w, label="unseen attacker (transfer)", color=ORANGE)
    ax.set_xticks(list(x))
    ax.set_xticklabels(groups)
    ax.set_ylabel("backdoor-detection AUROC")
    ax.set_ylim(0.4, 1.1)
    ax.axhline(0.5, color=CHANCE, lw=1, ls="--")
    ax.set_title("The 'cross-attacker overfitting' was a confound artifact")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    label_bars(ax, b1)
    label_bars(ax, b2)
    for i, (d, o) in enumerate(zip(diag, off)):
        ax.annotate(
            f"gap {d - o:.2f}",
            (i, max(d, o) + 0.06),
            ha="center",
            fontsize=9,
            color="#444",
        )
    fig.tight_layout()
    fig.savefig(OUT / "cross_attacker.png", bbox_inches="tight")
    plt.close(fig)


inversion()
transfer()
print("wrote", OUT / "inversion.png", "and", OUT / "cross_attacker.png")
