"""Draw the README figures from the result files in ``results/``: ``python benchmark/figures.py``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREEN, ORANGE, GREY, INK = "#184ec6", "#00916c", "#ad4915", "#8a94a6", "#172134"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.dpi": 160,
    }
)


def events_found() -> None:
    rows = json.loads((ROOT / "results/associate_aftershock.json").read_text())
    level = rows["levels"]["14 picks, 5 P and 5 S"]
    bars = [
        ("Recording as it is", level["as recorded"]["catalogue_found"], GREY),
        ("Analyst picks", level["analyst picks"]["catalogue_found"], GREY),
        ("Transformer", level["tf"]["catalogue_found"], GREY),
        ("DPRNN (this work)", level["dprnn-3"]["catalogue_found"], BLUE),
    ]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (_name, value, colour) in enumerate(bars):
        ax.barh(i, value, color=colour, height=0.6)
        ax.text(value + 2, i, f"{value}", va="center", fontweight="bold" if colour == BLUE else "normal")
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, rows["catalogue_events"])
    ax.set_xlabel(f"Catalogued earthquakes found, of {rows['catalogue_events']} (first hour after the M6.4)")
    ax.tick_params(left=False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/ridgecrest_events.png")


def delay() -> None:
    fits = json.loads((ROOT / "results/omori_v2.json").read_text())["fits"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, shock, title in zip(axes, ("m64", "m71"), ("After the M6.4", "After the M7.1"), strict=True):
        for kind, colour, shift, label in (("raw", ORANGE, -0.04, "Naive fit"), ("corrected", BLUE, 0.04, "Corrected")):
            for row in fits:
                if row["mainshock"] != shock or row["band"] != "broad" or row["arm"] != "separated" or kind not in row:
                    continue
                fit = row[kind]
                low = fit["c_low"] if fit["c_low"] is not None else 0.1
                high = fit["c_high"] if fit["c_high"] is not None else 1e5
                x = row["cutoff"] + shift
                ax.plot([x, x], [low, high], color=colour, lw=2, solid_capstyle="round")
                ax.plot(
                    x,
                    max(fit["c"], 0.13),
                    "o",
                    color=colour,
                    ms=8,
                    mec="white",
                    mew=1.5,
                    label=label if row["cutoff"] == 3.0 else None,
                )
        ax.set_yscale("log")
        ax.set_ylim(0.1, 3e4)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Smallest event counted (station magnitude)")
        ax.set_xticks([2.5, 3.0, 3.5, 4.0])
        ax.grid(axis="y", color=GREY, alpha=0.25, lw=0.6)
    axes[0].set_ylabel("Delay before decay, c (s)")
    axes[0].text(2.62, 1.5, "bars that reach the floor\ninclude zero", fontsize=9, color=GREY)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/aftershock_delay.png")


if __name__ == "__main__":
    events_found()
    delay()
