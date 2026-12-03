"""Web Appendix Figure WA-K1: the distributional estimate by half-year for two groups of articles, as in Liang and colleagues' Fig. 3.

    python code/web_appendix_figure_k1.py [--data <folder>] [--out <folder>]

Reads data/estimate/article_characteristics.csv. Rows of panels: (a) articles whose first author published the
configured number of articles or more in the five journals that year, against fewer (config census.
frequent_author_papers); (b) articles more similar to their nearest article in the census against less similar;
(c) shorter against longer articles than the median. Columns: the front of the article and the general discussion.
The lighter bar is the first group of each pair and the darker bar the second. A characteristic that the file does not
give yet is drawn as an empty panel with a note.
Writes paper/figures/web_appendix_figure_k1.pdf and .png and paper/numbers/web_appendix_figure_k1.json (figwa_g1_n_mean, figwa_g1_n_min, figwa_g1_n_max:
articles per group and half-year; figwa_g1_author_papers_cut).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402

SCRIPT = "code/web_appendix_figure_k1.py"
TITLES = {"front": "Abstract, introduction and background", "general_discussion": "General discussion", "introduction": "Introduction"}


WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def number(n):
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def fewer(cut):
    """The other group of the frequent-author split: every first author has at least one article that year."""
    if cut - 1 <= 1:
        return "one article"
    return f"{number(cut - 1)} or fewer articles"


def rows_spec(cfg, median_words=None):
    """The groups and their labels, in the wording of Liang and colleagues' Fig. 3 ('Papers by first authors with
    ≤2 preprints in the year', 'Longer papers (>5,000 words)'), with the articles of the seven marketing journals in place of preprints."""
    cut = int(cfg["census"]["frequent_author_papers"])
    long_ = f" (>{median_words:,} words)" if median_words else " (above the median length)"
    short = f" (≤{median_words:,} words)" if median_words else " (at or below the median length)"
    return [
        ("author_frequency", "peach", [("not frequent", f"Articles by first authors with ≤{cut - 1} article"
                                                        f"{'' if cut - 1 == 1 else 's'} in the journals in the year"),
                                       ("frequent", f"Articles by first authors with ≥{cut} articles in the journals "
                                                    "in the year")]),
        ("similarity", "lilac", [("less similar", "Articles less similar to their nearest article (above the median "
                                                  "distance)"),
                                 ("more similar", "Articles more similar to their nearest article (below the median "
                                                  "distance)")]),
        ("length", "teal", [("longer", "Longer articles" + long_), ("shorter", "Shorter articles" + short)]),
    ]


def median_words(a):
    """The median length of an article, in words (the estimate step's articles_median_words), or None."""
    f = a.data / "paper/numbers/estimate.json"
    if not f.exists():
        return None
    import json
    v = json.loads(f.read_text(encoding="utf-8")).get("articles_median_words")
    return int(v["value"]) if v else None


def rows(a):
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/article_characteristics.csv")))
    for c, v in (("family", fc.get("family", "pooled")), ("vocabulary", fc.get("vocabulary", "all")),
                 ("journal", F.pooled_journal(d))):
        if c in d.columns:
            d = d[d[c] == v]
    d["group"] = d["group"].astype(str).str.replace("_", " ")
    return F.estimate_rows(d)


def sections(a, d):
    want = F.fig_cfg(a.cfg).get("fig3_sections", ["front", "general_discussion"])
    have = set(d.section)
    return [s if s in have else ("introduction" if s == "front" and "introduction" in have else s) for s in want]


def paired_bars(ax, d, hs, groups, shades):
    w = 0.38
    for k, ((g, label), colour) in enumerate(zip(groups, shades)):
        e = F.on_axis(d[d.group == g], hs)
        x = e.x + (k - 0.5) * w
        err = np.vstack([np.clip(e.alpha_mle - e.lo_article, 0, None), np.clip(e.hi_article - e.alpha_mle, 0, None)])
        ax.bar(x, e.alpha_mle, width=w * 0.92, color=colour, label=label, zorder=2)
        ax.errorbar(x, e.alpha_mle, yerr=err, fmt="none", ecolor="#333333", elinewidth=0.5, capthick=0.5,
                    capsize=1.0, zorder=3)


def draw(a, d):
    F.style()
    hs = F.halves(a.cfg)
    # the median length in the legend, a shared row too (0: not known)
    words = F.values(a, "median_article_length", lambda a: {"words": median_words(a) or 0})["words"]
    spec = rows_spec(a.cfg, words or None)
    secs = sections(a, d)
    fig, axes = F.plt.subplots(len(spec), len(secs), figsize=(F.WIDTH, 60 * F.MM * len(spec)), squeeze=False)
    # the top of the drawn groups only (the file also has other characteristics, such as region)
    drawn = d[d.period.isin(hs) & d.characteristic.isin([s[0] for s in spec]) & d.section.isin(secs)]
    top = drawn.hi_article.max() * 1.12
    floors = F.estimate_floors(a)   # each section's floor, drawn as a grey line and band behind the bars
    for r, (char, pair, groups) in enumerate(spec):
        for c, sec in enumerate(secs):
            ax = axes[r][c]
            sub = d[(d.characteristic == char) & (d.section == sec)]
            F.year_axis(ax, hs)
            F.launch_line(ax, a.cfg, hs, text=False)
            if sub.empty:
                ax.text(0.75, 0.5, "Not estimated yet", transform=ax.transAxes, ha="center", va="center",
                        color="#888888")
            else:
                F.floor_band(ax, floors.get(sec))
                paired_bars(ax, sub, hs, groups, F.PAIRS[pair])
            F.percent_axis(ax, label=F.ALPHA_LABEL if c == 0 else "", top=top)   # the long label once per row
            if r == 0:
                ax.set_title(TITLES.get(sec, sec), pad=6)
            if c == 0:
                F.panel_letter(ax, "abc"[r], x=-0.12)
            if c == 0:   # the two groups are the same along a row: one legend under the row, side by side
                ax.legend(handles=[F.plt.Rectangle((0, 0), 1, 1, color=F.PAIRS[pair][k]) for k in range(2)],
                          labels=[g[1] for g in groups], loc="upper left", bbox_to_anchor=(0, -0.12),
                          handlelength=1.0, borderaxespad=0, ncol=2, columnspacing=2.0)
    fig.subplots_adjust(hspace=0.62, wspace=0.18)
    return fig


def main(argv=None):
    a = F.args(argv, __doc__)
    d = rows(a)
    F.save(draw(a, d), a.out, "web_appendix_figure_k1")
    hs = set(F.halves(a.cfg))
    chars = [s[0] for s in rows_spec(a.cfg)]
    secs = sections(a, d)
    n = F.counts(d[d.characteristic.isin(chars) & d.section.isin(secs) & d.period.isin(hs)].n_articles)
    F.write_numbers(a.out, "web_appendix_figure_k1", SCRIPT, {"figwa_g1_n_mean": n["mean"], "figwa_g1_n_min": n["min"],
                                                 "figwa_g1_n_max": n["max"],
                                                 "figwa_g1_author_papers_cut": int(a.cfg["census"]["frequent_author_papers"])})


if __name__ == "__main__":
    main()
