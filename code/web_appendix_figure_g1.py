"""Figure WA-G1: each measure on paragraphs written before ChatGPT, as published and after each kind of editing with a
language model.

    python code/web_appendix_figure_g1.py [--data <folder>] [--out <folder>]

From data/edited/scores.csv (measure, condition, model, value, lo, hi, n_paragraphs), the rows pooled over the editing
models (model 'all', the abstract, introduction and conceptual background, every word): the distributional estimate and Pangram's share of words in
AI-generated and in AI-assisted windows, on the original paragraphs and after proofreading, language editing,
rewriting and writing from an outline, with 95 percent intervals. A measure is drawn only when the file has rows for
it, so the marker index joins once a marker is kept. Each model's own rows are in Web Appendix G.
Writes paper/figures/web_appendix_figure_g1.pdf and .png and paper/numbers/web_appendix_figure_g1.json (fig3_n_mean, fig3_n_min, fig3_n_max:
paragraphs per measure and kind of editing).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402

SCRIPT = "code/web_appendix_figure_g1.py"
MEASURES = [("estimate", "Distributional\nestimate"), ("pangram_ai", "Pangram:\nAI-generated words"),
            ("pangram_assisted", "Pangram:\nAI-assisted words"), ("marker_index", "Marker index")]
# the original paragraphs in grey; the four kinds of editing in one hue, from the lightest edit to the heaviest
CONDITIONS = [("original", "Original paragraphs", "#b5b0aa"), ("proofread", "Proofreading", "#c6dbef"),
              ("language_edit", "Language editing", "#86b4d9"), ("rewrite", "Rewriting", "#3f7fbf"),
              ("outline", "Writing from an outline", "#1c4e80")]


def edited(a):
    """The edited set's scores pooled over the editing models (model 'all')."""
    d = pd.read_csv(F.need(F.path(a, "data/edited/scores.csv")))
    if "model" in d.columns:
        d = d[d.model == "all"]
    return F.one_row_per(F.edited_main(d), ["measure", "condition"])


def draw(a, ed):
    F.style()
    measures = [(m, lab) for m, lab in MEASURES if (ed.measure == m).any()]   # no empty group of bars
    fig, ax = F.plt.subplots(figsize=(F.WIDTH, 70 * F.MM))
    w = 0.8 / len(CONDITIONS)
    x0 = np.arange(len(measures))
    for k, (c, label, col) in enumerate(CONDITIONS):
        g = ed[ed.condition == c].set_index("measure").reindex([m for m, _ in measures])
        x = x0 - 0.4 + w * (k + 0.5)
        err = np.vstack([np.clip(g.value - g.lo, 0, None), np.clip(g.hi - g.value, 0, None)])
        ax.bar(x, g.value, width=w * 0.92, color=col, label=label, zorder=2)
        ax.errorbar(x, g.value, yerr=err, fmt="none", ecolor="#333333", elinewidth=0.5, capthick=0.5, capsize=1.0,
                    zorder=3)
    ax.set_xticks(x0)
    ax.set_xticklabels([lab for _, lab in measures])
    ax.set_xlim(-0.55, len(measures) - 0.45)
    F.percent_axis(ax, "Share of sentences or words", top=float(np.nanmax(ed.hi)) * 1.1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(CONDITIONS), handlelength=1.0,
              borderaxespad=0, columnspacing=1.2)
    fig.tight_layout()
    return fig


def main(argv=None):
    a = F.args(argv, __doc__)
    ed = edited(a)
    F.save(draw(a, ed), a.out, "web_appendix_figure_g1")
    vals = {}
    if "n_paragraphs" in ed.columns and ed.n_paragraphs.notna().any():
        n = F.counts(ed.n_paragraphs)
        vals = {"fig3_n_mean": n["mean"], "fig3_n_min": n["min"], "fig3_n_max": n["max"]}
    F.write_numbers(a.out, "web_appendix_figure_g1", SCRIPT, vals)


if __name__ == "__main__":
    main()
