"""Matplotlib style shared with ``plot_invariance_noise_grouped_envs`` figures.

Use via ``with plt.rc_context(RC_MATCH):`` and ``FIGSIZE_MATCH`` / ``PALETTE_THREE``.
No grid by default (callers should not enable ``ax.grid`` for format match).
"""

from __future__ import annotations

# Tab10 blue / orange / green (matplotlib defaults) — same as invariance grouped bars
PALETTE_THREE = ("#1f77b4", "#ff7f0e", "#2ca02c")

RC_MATCH = {
    "font.size": 40,
    "axes.titlesize": 50,
    "axes.labelsize": 39,
    "xtick.labelsize": 46,
    "ytick.labelsize": 44,
    "legend.fontsize": 35,
}

FIGSIZE_MATCH = (10.5, 7.0)

# Original line-plot scripts used this size; keeps axis scaling / layout closer to pre-style PDFs.
FIGSIZE_LINE_PLOTS = (10.0, 6.2)

# Use only these keys when updating line-plot scripts — do not merge full RC_MATCH into
# ``mpl.rcParams`` or ``plt.rc_context`` for those plots, or line widths / axes change.
FONT_RC_MATCH = {
    "font.size": RC_MATCH["font.size"],
    "axes.titlesize": RC_MATCH["axes.titlesize"],
    "axes.labelsize": RC_MATCH["axes.labelsize"],
    "xtick.labelsize": RC_MATCH["xtick.labelsize"],
    "ytick.labelsize": RC_MATCH["ytick.labelsize"],
    "legend.fontsize": RC_MATCH["legend.fontsize"],
}
