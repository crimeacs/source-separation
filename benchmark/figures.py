"""Draw the README figures from the result files in ``results/``: ``python benchmark/figures.py``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREEN, ORANGE, GREY, INK = "#184ec6", "#00916c", "#ad4915", "#8a94a6", "#172134"
PANEL = "#f4f5f8"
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


def card(fig, box, label):
    """A rounded panel with a small heading; returns an axes that fills it in panel coordinates."""
    from matplotlib.patches import FancyBboxPatch

    x, y, w, h = box
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.012",
            fc=PANEL,
            ec="none",
            transform=fig.transFigure,
            zorder=0,
        )
    )
    fig.text(x + 0.016, y + h - 0.034, label.upper(), fontsize=9.5, color=GREY, fontweight="bold")
    ax = fig.add_axes(box, zorder=1)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return ax


def abstract() -> None:
    """Visual abstract: what the model does on one record, and what that buys on real aftershock records."""
    import numpy as np

    example = np.load(ROOT / "results/example_aftershock.npz")
    events = json.loads((ROOT / "results/associate_aftershock.json").read_text())
    strict = events["levels"]["14 picks, 5 P and 5 S"]
    picks = json.loads((ROOT / "results/ridgecrest_aftershock.json").read_text())
    curve = json.loads((ROOT / "results/detection_curve.json").read_text())
    total = events["catalogue_events"]
    before, after = strict["as recorded"]["catalogue_found"], strict["dprnn-3"]["catalogue_found"]
    analysts = strict["analyst picks"]["catalogue_found"]

    fig = plt.figure(figsize=(14, 9.4))
    fig.patch.set_facecolor("white")
    fig.text(0.04, 0.945, "SEDENOSS", fontsize=13, fontweight="bold", color=BLUE)
    fig.text(0.04, 0.895, "One seismogram in. The earthquakes hidden in it, out.", fontsize=25, fontweight="bold")
    fig.text(
        0.04,
        0.858,
        "A dual-path recurrent network separates overlapping signals recorded at a single station.",
        fontsize=13,
        color=GREY,
    )

    # What it does: one record, three outputs.
    time = np.arange(example["mixture"].shape[-1]) / 100.0
    left = card(fig, (0.04, 0.47, 0.355, 0.355), "What the station records")
    # One vertical scale for every trace; the sharp first arrival runs off it so the rest can be seen.
    scale = 1.25 * float(np.percentile(np.abs(example["mixture"]), 99.7))
    trace = left.inset_axes([0.05, 0.27, 0.9, 0.5])
    trace.plot(time, example["mixture"], color=INK, lw=0.6)
    trace.set_ylim(-scale, scale)
    trace.set_xlim(0, 60)
    trace.set_axis_off()
    left.text(0.05, 0.1, "It looks like one earthquake.", fontsize=12.5)
    left.plot([0.05, 0.05 + 0.9 * 10 / 60], [0.22, 0.22], color=GREY, lw=1.5, solid_capstyle="butt")
    left.text(0.05 + 0.9 * 10 / 60 + 0.012, 0.22, "10 s", fontsize=9.5, color=GREY, va="center")

    fig.text(0.4225, 0.665, "SEDENOSS", fontsize=10.5, fontweight="bold", color=BLUE, ha="center")
    fig.add_artist(
        matplotlib.patches.FancyArrowPatch(
            (0.402, 0.6475),
            (0.443, 0.6475),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=22,
            color=BLUE,
            lw=2.2,
        )
    )
    fig.text(0.4225, 0.615, "0.8 M\nparameters", fontsize=9, color=GREY, ha="center", va="top")

    right = card(fig, (0.45, 0.47, 0.51, 0.355), "What the network returns")
    rows = (("Earthquake 1", BLUE), ("Earthquake 2, hidden in the first", ORANGE), ("Background noise", GREY))
    for k, (name, colour) in enumerate(rows):
        ax = right.inset_axes([0.3, 0.6 - 0.26 * k, 0.67, 0.25])
        ax.plot(time, example["sources"][k], color="#c9ced8", lw=2.2)
        ax.plot(time, example["estimates"][k], color=colour, lw=0.6)
        ax.set_ylim(-scale, scale)
        ax.set_xlim(0, 60)
        ax.set_axis_off()
        right.text(
            0.03, 0.72 - 0.26 * k, name.split(",")[0], fontsize=12.5, fontweight="bold", color=colour, va="center"
        )
        if "," in name:
            right.text(0.03, 0.655 - 0.26 * k, name.split(", ")[1], fontsize=10, color=GREY, va="center")
    right.text(0.97, 0.055, "pale line: the true signal (held-out test record)", fontsize=9.5, color=GREY, ha="right")

    # What it buys: three measurements on real records.
    fig.text(
        0.04,
        0.425,
        "Measured on real records: the first hour after the 2019 M6.4 Ridgecrest earthquake, 14 stations",
        fontsize=13,
        fontweight="bold",
    )

    first = card(fig, (0.04, 0.045, 0.3, 0.355), "Earthquakes found")
    first.text(0.055, 0.74, f"{before}", fontsize=30, fontweight="bold", color=GREY, va="center")
    first.text(0.215, 0.74, "\u2192", fontsize=26, color=GREY, va="center")
    first.text(0.33, 0.74, f"{after}", fontsize=44, fontweight="bold", color=BLUE, va="center")
    first.text(0.67, 0.74, f"of {total}\ncatalogued", fontsize=11, color=GREY, va="center")
    columns = 22
    for i in range(total):
        colour = GREY if i < before else (BLUE if i < after else "none")
        first.plot(
            0.07 + (i % columns) * 0.0405,
            0.6 - (i // columns) * 0.05,
            "o",
            ms=6.2,
            color=colour,
            mec="#c9ced8" if colour == "none" else colour,
            mew=1,
        )
    first.text(
        0.055,
        0.055,
        f"Same picker, before and after separation.\nAnalysts' own picks give {analysts}.",
        fontsize=10.5,
        color=INK,
        linespacing=1.35,
    )

    second = card(fig, (0.35, 0.045, 0.3, 0.355), "Analyst picks recovered")
    overall = picks["overall"]
    small = picks["by_magnitude"]["M 0-2"]
    bars = (
        ("All earthquakes", overall["as recorded"]["recall"], overall["dprnn-3"]["recall"]),
        ("Magnitude below 2", small["as recorded"]["recall"], small["dprnn-3"]["recall"]),
    )
    for k, (name, low, high) in enumerate(bars):
        y = 0.6 - 0.3 * k
        second.text(0.055, y + 0.115, name, fontsize=11.5, fontweight="bold")
        for value, colour, dy in ((low, GREY, 0.035), (high, BLUE, -0.045)):
            second.plot([0.06, 0.06 + 0.66], [y + dy] * 2, color="#e3e6ec", lw=9, solid_capstyle="round")
            second.plot([0.06, 0.06 + 0.66 * value], [y + dy] * 2, color=colour, lw=9, solid_capstyle="round")
            second.text(
                0.76,
                y + dy,
                f"{100 * value:.0f}%",
                fontsize=14 if colour == BLUE else 12,
                fontweight="bold",
                color=colour,
                va="center",
            )
    second.text(
        0.055,
        0.055,
        "Grey: the recording as it is.  Blue: after separation.\n2,803 picks made by analysts.",
        fontsize=10.5,
        linespacing=1.35,
    )

    third = card(fig, (0.66, 0.045, 0.3, 0.355), "Smaller earthquakes become visible")
    ax = third.inset_axes([0.15, 0.3, 0.78, 0.48])
    x = np.array(curve["bins_db"])
    ax.plot(x, 100 * np.array(curve["recording"]), color=GREY, lw=2.2)
    ax.plot(x, 100 * np.array(curve["separated"]), color=BLUE, lw=2.6)
    ax.fill_between(x, 100 * np.array(curve["recording"]), 100 * np.array(curve["separated"]), color=BLUE, alpha=0.1)
    ax.text(27, 70, "recording", color=GREY, fontsize=10.5, ha="left", va="top")
    ax.text(15.5, 78, "after\nseparation", color=BLUE, fontsize=10.5, fontweight="bold", ha="right", va="center")
    ax.set_xlim(0, 42)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100], ["0", "50", "100%"])
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.tick_params(length=0, labelsize=9.5, colors=GREY)
    ax.spines[["left", "bottom"]].set_color("#c9ced8")
    ax.grid(axis="y", color="#c9ced8", lw=0.6, alpha=0.6)
    ax.set_facecolor("none")
    ax.set_xlabel("Size of an added earthquake above the background (dB)", fontsize=9.5, color=GREY)
    third.text(
        0.055,
        0.055,
        f"Share found of {curve['total']:,} known earthquakes added\nto the real records.",
        fontsize=10.5,
        linespacing=1.35,
    )

    fig.savefig(ROOT / "docs/figures/visual_abstract.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    events_found()
    delay()
    abstract()
