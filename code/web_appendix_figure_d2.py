"""Figure WA-D2: the distributional estimate against known shares of model-written sentences, for each part of the article.

    python code/web_appendix_figure_d2.py [--data <folder>] [--out <folder>]

Reads data/estimate/validation.csv: for each section and vocabulary (every word, or the words that are mostly
adjectives, adverbs or verbs), the estimated share in mixes of human sentences of 2022 and model sentences, both left out of the fit,
sentences in known shares. One panel per section, as in Liang and colleagues' Fig. 2: on a numeric axis of the known
share, each vocabulary as points with 95 percent intervals joined by a thin line, side by side around each share, and
a dashed diagonal where the estimate equals the known share. Writes paper/figures/web_appendix_figure_d2.pdf and .png. Its sentence count is reported by the estimate itself
(fig2_n_sentences in paper/numbers/estimate.json), so this script writes no numbers.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402

SCRIPT = "code/web_appendix_figure_d2.py"
TITLES = {"abstract": "Abstract", "introduction": "Introduction", "theory": "Conceptual background",
          "general_discussion": "General discussion", "front": "Abstract, introduction and background"}
# the full vocabulary in the accent colour, the three parts of speech in muted tones, each with its own marker
VOCAB = {"all": ("Full vocabulary", "#c8372d", "o"), "adjectives": ("Adjectives", "#4f6d8a", "s"),
         "adverbs": ("Adverbs", "#8a9bab", "^"), "verbs": ("Verbs", "#b0a58f", "D")}
OFFSET = 0.0045   # the vocabularies side by side around each known share, in units of the share (0.45 points)


def rows(a):
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/validation.csv")))
    d = d[(d.family == fc.get("family", "pooled")) & d.vocabulary.isin(fc.get("fig2_vocabularies", list(VOCAB)))]
    return F.no_empty_vocabulary(F.one_row_per(d, ["section", "vocabulary", "alpha_true"]))


def draw(a, d):
    F.style()
    secs = [s for s in a.cfg["sections"] if s in set(d.section)]
    vocabs = [v for v in F.fig_cfg(a.cfg).get("fig2_vocabularies", list(VOCAB)) if v in set(d.vocabulary)]
    ncol = 2
    nrow = int(np.ceil(len(secs) / ncol))
    fig, axes = F.plt.subplots(nrow, ncol, figsize=(F.WIDTH, 70 * F.MM * nrow), squeeze=False)
    alphas = np.array(sorted(d.alpha_true.unique()), dtype=float)
    top = float(np.ceil(max(d.hi_article.max(), alphas.max()) * 10 + 0.5) / 10)   # the next 10 percent above
    pct = F.matplotlib.ticker.FuncFormatter(lambda v, _: f"{round(v * 100):g}%")
    for i, sec in enumerate(secs):
        ax = axes.flat[i]
        # the known share: estimated equals true
        edge = min(top, float(alphas.max()) + 0.02)   # stops at the panel's right edge, never drawn past it
        ax.plot([0, edge], [0, edge], ls=(0, (3, 2)), color="#9a9a9a", lw=0.8, zorder=1, label="Known share")
        for k, v in enumerate(vocabs):
            name, colour, marker = VOCAB[v]
            g = d[(d.section == sec) & (d.vocabulary == v)].set_index("alpha_true").reindex(alphas)
            x = alphas + (k - (len(vocabs) - 1) / 2) * OFFSET
            err = np.vstack([np.clip(g.alpha_mle - g.lo_article, 0, None),
                             np.clip(g.hi_article - g.alpha_mle, 0, None)])
            full = v == "all"
            ax.errorbar(x, g.alpha_mle, yerr=err, fmt=marker + "-", color=colour, ms=2.6 if full else 2.2,
                        lw=0.7 if full else 0.5, elinewidth=0.6 if full else 0.45, capsize=0, mec=colour,
                        mfc=colour if full else "white", mew=0.6, zorder=4 if full else 3, label=name)
        ax.set_xlim(-0.015, alphas.max() + 0.02)
        ax.set_ylim(0, top)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(F.matplotlib.ticker.MultipleLocator(0.1))
            axis.set_major_formatter(pct)
        ax.set_xlabel("Known share of model-written sentences")
        if i % ncol == 0:   # the long label once per row, so it never reaches the panel to its left
            ax.set_ylabel(F.ALPHA_LABEL)
        ax.set_title(TITLES.get(sec, sec), pad=4)
        F.panel_letter(ax, "abcdefgh"[i])
    for ax in axes.flat[len(secs):]:
        ax.set_visible(False)
    fig.subplots_adjust(hspace=0.5, wspace=0.28, top=0.9)
    h, lab = axes.flat[0].get_legend_handles_labels()
    order = [lab.index(VOCAB[v][0]) for v in vocabs] + [lab.index("Known share")]
    fig.legend([h[j] for j in order], [lab[j] for j in order], loc="lower center", bbox_to_anchor=(0.5, 0.94),
               ncol=len(order), handlelength=2.0, columnspacing=1.6)
    return fig


def main(argv=None):
    a = F.args(argv, __doc__)
    F.save(draw(a, rows(a)), a.out, "web_appendix_figure_d2")


if __name__ == "__main__":
    main()
