"""Shared matplotlib style for thesis figures (sized for the LaTeX template)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FACTOR_COLORS = {"MKT": "#257de0", "SMB": "#f47230", "HML": "#00b894",
                 "RMW": "#f2a600", "CMA": "#6a4ce2"}
INK, QUIET, GRID = "#191919", "#666666", "#e5e5e5"
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.edgecolor": QUIET, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": QUIET, "ytick.color": QUIET,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "figure.dpi": 150, "savefig.bbox": "tight",
    "font.family": "serif",
})
