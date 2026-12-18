"""Shared plotting style. Palette is the validated categorical default.

Light  slots 1-4: worst adjacent CVD dE 9.1, normal-vision dE 22.9  -> PASS
Dark   slots 1-4: worst adjacent CVD dE 8.4, normal-vision dE 19.8  -> PASS

Light mode WARNs on contrast for aqua/yellow (<3:1 vs surface), so the relief
rule applies: every figure carries direct value labels AND writes a companion
CSV as the table view. Do not add a 5th+ series without re-validating.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

THEMES = {
    "light": {
        "series":    ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                      "#e87ba4", "#008300", "#4a3aa7", "#e34948"],
        "surface":   "#fcfcfb",
        "primary":   "#0b0b0b",
        "secondary": "#52514e",
        "muted":     "#8a8880",
        "grid":      "#e4e3df",
    },
    "dark": {
        "series":    ["#3987e5", "#d95926", "#199e70", "#c98500",
                      "#d55181", "#008300", "#9085e9", "#e66767"],
        "surface":   "#1a1a19",
        "primary":   "#ffffff",
        "secondary": "#c3c2b7",
        "muted":     "#8a8880",
        "grid":      "#383835",
    },
}

# sequential blue ramp (one hue, light -> dark) for magnitude encodings
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)


def apply(theme="light"):
    """Set rcParams for the given theme; returns the theme dict."""
    t = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": t["surface"],
        "axes.facecolor":   t["surface"],
        "savefig.facecolor": t["surface"],
        "text.color":       t["primary"],
        "axes.labelcolor":  t["secondary"],
        "axes.edgecolor":   t["grid"],
        "xtick.color":      t["secondary"],
        "ytick.color":      t["secondary"],
        "axes.titlecolor":  t["primary"],
        # recessive grid and axes: the data is the ink, not the frame
        "axes.grid":        True,
        "grid.color":       t["grid"],
        "grid.linewidth":   0.8,
        "axes.axisbelow":   True,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.spines.left":   False,
        "lines.linewidth":  2.0,
        "lines.markersize": 8,
        "font.size":        10,
        "axes.titlesize":   12,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad":    12,
        "legend.frameon":   False,
        "figure.dpi":       140,
    })
    return t


def save(fig, out_dir, name, table=None):
    """Write PNG + PDF, and the companion CSV that satisfies the relief rule."""
    from pathlib import Path
    d = Path(out_dir); d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    if table is not None:
        table.to_csv(d / f"{name}.csv", index=False)
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf" + (" / .csv" if table is not None else ""))
