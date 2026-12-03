"""Figure WA-D1: does the distributional estimate recover a known share of model-written sentences?

    python code/web_appendix_figure_d1.py [--data <folder>] [--out <folder>]

Reads data/estimate/validation.csv: the estimated share in mixes of human sentences of 2022 and model sentences, both
left out of the fit, in known shares. Two panels side by side, the front of the article and the general discussion,
the full vocabulary and the three model families pooled: each known share as a point with its 95 percent interval,
the dashed diagonal where the estimate equals the true share, and two labels on the plot (the estimate on purely
human text, and the slight shortfall at high shares). The four parts of the article and the three parts of speech are
in Figure WA-D2 (code/web_appendix_figure_d2.py). Writes paper/figures/web_appendix_figure_d1.pdf and .png and
paper/numbers/web_appendix_figure_d1.json (the estimate at a known share of zero and at the highest known share, for each panel).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402

SCRIPT = "code/web_appendix_figure_d1.py"
SECTIONS = {"front": "Abstract, introduction and background", "general_discussion": "General discussion"}
ACCENT = "#c8372d"


def rows(a):
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/validation.csv")))
    d = d[(d.family == fc.get("family", "pooled")) & (d.vocabulary == "all") & d.section.isin(list(SECTIONS))]
    return F.one_row_per(d, ["section", "alpha_true"])


def pct(v):
    return f"{v * 100:.1f}%"


def draw(a, d):
    F.style()
    secs = [s for s in SECTIONS if s in set(d.section)]
    fig, axes = F.plt.subplots(1, len(secs), figsize=(F.WIDTH, 78 * F.MM), squeeze=False, sharey=True)
    top = float(np.ceil(max(d.hi_article.max(), d.alpha_true.max()) * 10) / 10)
    fmt = F.matplotlib.ticker.FuncFormatter(lambda v, _: f"{round(v * 100):g}%")
    for i, sec in enumerate(secs):
        ax = axes[0][i]
        g = d[d.section == sec].sort_values("alpha_true")
        ax.plot([0, top], [0, top], ls=(0, (4, 3)), color="#8a8a8a", lw=1.0, zorder=1)
        # the diagonal is named at its top end, to the left of the line
        ax.text(0.43 * top / 0.5, 0.45 * top / 0.5, "Estimate equals the true share", ha="right", va="center",
                color="#6a6a6a", fontsize=7)
        err = np.vstack([np.clip(g.alpha_mle - g.lo_article, 0, None), np.clip(g.hi_article - g.alpha_mle, 0, None)])
        ax.errorbar(g.alpha_true, g.alpha_mle, yerr=err, fmt="o", color=ACCENT, ms=4.2, elinewidth=1.0, capsize=0,
                    mec="white", mew=0.6, zorder=3)
        z = g.iloc[0]
        # the estimate on purely human text, under the first point and right of the diagonal
        ax.text(0.04, 0.015, f"Purely human text: {pct(z.alpha_mle)}", ha="left", va="center", fontsize=7.5)
        # the shortfall, under the points of the highest known shares
        # said only where it is true: the estimate at the highest known share is below that share
        h = g[g.alpha_true >= 0.8 * g.alpha_true.max()]
        if len(h) and g.iloc[-1].alpha_mle < g.iloc[-1].alpha_true and h.lo_article.notna().all():
            y = max(float(h.lo_article.min()) - 0.012, 0.35 * top)
            ax.text(top, y, "Slightly low\nat high shares", ha="right", va="top", fontsize=7.5)
        ax.set_xlim(-0.02, top + 0.02)
        ax.set_ylim(0, top + 0.02)
        ax.set_aspect("equal")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(F.matplotlib.ticker.MultipleLocator(0.1))
            axis.set_major_formatter(fmt)
        ax.set_xlabel("Share of model-written sentences we mixed in")
        if i == 0:
            ax.set_ylabel("Share the method estimated")
        ax.set_title(SECTIONS[sec], pad=6)
        if len(secs) > 1:
            F.panel_letter(ax, "ab"[i], x=-0.12 if i == 0 else -0.04)
    fig.subplots_adjust(wspace=0.12, left=0.1, right=0.98, bottom=0.16, top=0.9)
    return fig


def numbers(d):
    out = {}
    for sec in SECTIONS:
        g = d[d.section == sec].sort_values("alpha_true")
        if g.empty:
            continue
        out[f"fig2_zero_{sec}_pct"] = round(float(g.iloc[0].alpha_mle) * 100, 1)
        out[f"fig2_top_true_{sec}_pct"] = round(float(g.iloc[-1].alpha_true) * 100, 1)
        out[f"fig2_top_est_{sec}_pct"] = round(float(g.iloc[-1].alpha_mle) * 100, 1)
    return out


def main(argv=None):
    a = F.args(argv, __doc__)
    d = rows(a)
    F.save(draw(a, d), a.out, "web_appendix_figure_d1")
    F.write_numbers(a.out, "web_appendix_figure_d1", SCRIPT, numbers(d))


if __name__ == "__main__":
    main()
