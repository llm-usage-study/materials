"""Figure WA-I2: the share of text written or edited with language models, by half-year, 2019 to 2026, laid out like
Liang and colleagues' Fig. 1 (Nature Human Behaviour 2025).

    python code/web_appendix_figure_i2.py [--data <folder>] [--out <folder>]

(a) The distributional estimate (estimated alpha, the share of sentences modified by a model) for the front of the
    article (abstract, introduction and theory) and for the general discussion, every checked article of the seven
    journals (journal 'all' of data/estimate/llm_modified_share.csv, family pooled, all words), with 95 percent
    intervals from bootstrap samples of articles, and the estimate on the articles online in
    2022, outside every fit, as a grey band.
(b) Pangram 4.1: the share of articles with at least one AI-generated window (code/pangram_prevalence.py's
    article table), the seven journals.
(c) Pangram 4.1: the share of sentences in AI-generated windows (code/pangram_levels.py's article units), the
    seven journals.
(b) and (c) are the census's shares estimated from the scored articles (pangram_prevalence.stratified): each journal
and half-year weighs by its articles in the census, and a half-year in which Pangram did not score every article of
some journal has a 95 percent interval with the finite-population correction; the others have none.
Writes paper/figures/web_appendix_figure_i2.pdf and .png, and paper/numbers/web_appendix_figure_i2.json: fig1_n_mean, fig1_n_min, fig1_n_max
(articles per half-year in panel a, front), fig1_pg_n_mean, fig1_pg_n_min, fig1_pg_n_max (articles per half-year in
panels b and c), and the values of the last half-year (fig1_last_year and fig1_last_half, 1 or 2; fig1_last_front, fig1_last_gd,
fig1_last_pg_articles, fig1_last_pg_sentences, in percent) and of the floor (fig1_floor_front).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
import pangram_levels as L  # noqa: E402
import pangram_prevalence as P  # noqa: E402

SCRIPT = "code/web_appendix_figure_i2.py"
SECTIONS = [("front", "Abstract, introduction and background", "#d62728"),
            ("general_discussion", "General discussion", "#ff7f0e")]
PG_ARTICLES = "#1f77b4"
PG_SENTENCES = "#2ca02c"
LAUNCH = "#8c564b"
NOTE = "#555555"
SEVEN = "the seven journals (JCR, JCP, JMR, JM, Marketing Science, JAMS, IJRM)"


def half_period(d, _launch=None):
    return F.half_of(d)


def estimate(a):
    """The estimate's rows for the seven journals pooled (journal 'all', every checked article), family pooled, all
    words: one per section and period; (rows, journal)."""
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/llm_modified_share.csv")), dtype={"period": str})
    journal = F.pooled_journal(d)
    d = d[(d.journal == journal) & (d.family == fc.get("family", "pooled"))
          & (d.vocabulary == fc.get("vocabulary", "all"))]
    return F.estimate_rows(d), journal


def pangram_articles(a):
    """code/pangram_prevalence.py's table of scored articles of the seven journals, by half-year."""
    F.need(a.data / "data/pangram/items.jsonl")
    F.need(a.data / "data/pangram/windows.jsonl")
    return P.article_table(a.data, a.cfg, a.data / "data/census/census.csv", half_period)


def pangram_units(a):
    """code/pangram_levels.py's article units of the seven journals, by half-year."""
    try:
        return L.article_units(a.data, a.cfg, a.data / "data/census/census.csv", half_period, later=True)
    except FileNotFoundError:
        return []


def pangram_by_half(arts, units, hs, pop=None):
    """Per half-year: the scored articles, and the census's share of articles with an AI-generated window and of
    sentences in AI-generated windows, estimated from the scored articles of each journal (pangram_prevalence.
    stratified, pop {(journal, half): N_h}), with the 95 percent interval and the number of journals whose articles
    of that half-year Pangram did not all score (no interval is drawn when it is 0). A half-year with no scored
    article has no value."""
    pop = pop or {}
    rows = []
    for h in hs:
        g = [x for x in arts.values() if x["period"] == h]
        u = [x for x in units if x["period"] == h]
        strata = {k: n for k, n in pop.items() if k[1] == h}
        r = dict(period=h, n_articles=len(g), incomplete=P.coverage(g, strata)[2] if g else 0)
        for col, group, parts_of in (("articles_any_generated", g, None), ("sentences_generated", u, L.parts)):
            v = P.stratified(group, strata, parts_of).get(col) if group else None
            r[col], r[col + "_lo"], r[col + "_hi"] = v if v else (np.nan, np.nan, np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def top_of(values, step):
    """A y-axis top fitted to the data: the largest value plus a tenth, rounded up to the step (a fraction)."""
    v = np.nanmax(np.asarray(values, dtype=float)) if len(values) else np.nan
    if not np.isfinite(v) or v <= 0:
        return step
    return math.ceil(v * 1.1 / step) * step


def draw(a, est, pg, journal="five"):
    """Three stacked panels on one half-year axis, at the journal's type sizes (7 pt text, 6 pt ticks). Panel a's
    legend says once what all three panels cover; the launch line is labelled once, in panel a, where no point is."""
    F.style()
    hs = F.halves(a.cfg)
    x = np.arange(len(hs))
    lx = F.launch_x(a.cfg, hs)
    fig, axes = F.plt.subplots(3, 1, figsize=(F.WIDTH, 170 * F.MM), sharex=True)
    # (a) the estimate, two sections, with the front's false-positive rate (the 2022 articles left out of the fit)
    ax = axes[0]
    his = []
    for sec, label, col in SECTIONS:
        d = F.on_axis(est[est.section == sec], hs)
        if len(d):
            F.errorbar(ax, d.x, d.alpha_mle, d.lo_article, d.hi_article, col, ms=2.8, lw=1.0, label=label)
            his.append(float(np.nanmax(d.hi_article)))
    fl = F.floor_row(est[est.section == "front"], journal)
    if fl is not None:
        F.floor_band(ax, fl)
        ax.add_patch(F.matplotlib.patches.Rectangle((0, 0), 0, 0, color=F.FLOOR, alpha=0.3, lw=0,
                                                   label=f"False-positive rate, abstract, introduction\nand background: articles of 2022 "
                                                         f"({float(fl.alpha_mle) * 100:.1f}%)"))
    # the legend stays left of the launch line; which journals the panels cover is said under the figure
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
    F.percent_axis(ax, F.ALPHA_LABEL, top=top_of(his, 0.05) * 1.25)
    # (b) and (c) Pangram: the census's share, each journal and half-year weighted by its articles; an interval only
    # for a half-year with articles that Pangram did not score
    panels = [(axes[1], "articles_any_generated", "Articles with an\nAI-generated passage", PG_ARTICLES, 0.1,
               "Pangram 4.1, share of articles"),
              (axes[2], "sentences_generated", "Sentences labeled as\nAI-generated", PG_SENTENCES, 0.04,
               "Pangram 4.1, share of sentences")]
    for ax, col, ylabel, colour, step, title in panels:
        y = pg[col].to_numpy(dtype=float)
        ok = np.isfinite(y)
        ax.plot(x[ok], y[ok], color=colour, marker="o", ms=2.8, lw=1.0)
        part = ok & (pg.incomplete.to_numpy() > 0)
        lo, hi = pg[col + "_lo"].to_numpy(dtype=float), pg[col + "_hi"].to_numpy(dtype=float)
        ax.errorbar(x[part], y[part], yerr=np.vstack([np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)])[:, part],
                    fmt="none", ecolor=colour, elinewidth=0.6, capsize=1.2, capthick=0.6)
        F.percent_axis(ax, ylabel, top=top_of(np.r_[y[ok], hi[part]], step))
        # in the upper left, where every point before 2024 is near zero
        ax.text(0.01, 0.96, title, transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=NOTE)
    for i, ax in enumerate(axes):
        ax.axvline(lx, color=LAUNCH, ls=(0, (4, 3)), lw=0.8, zorder=0)   # no gridlines, as in Liang's Fig. 1
        F.panel_letter(ax, "abc"[i], x=-0.09, y=1.0)
    d = F.S.as_date(a.cfg["chatgpt_launch"])
    # labelled once, in panel b, where the space right of the line is empty until 2025
    axes[1].text(lx + 0.12, 0.96, f"ChatGPT launch\n{d.day} {d:%b} {d.year}", transform=axes[1].get_xaxis_transform(),
                 color=LAUNCH, ha="left", va="top", fontsize=6, linespacing=1.1)
    axes[2].set_xlim(-0.6, len(hs) - 0.4)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"{h[:4]}.{1 if h.endswith('H1') else 7}" for h in hs], rotation=45, ha="right")
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=1.2)
    return fig


def main(argv=None):
    a = F.args(argv, __doc__)
    hs = F.halves(a.cfg)
    est, journal = estimate(a)
    pg = F.frame(a, "pangram_shares_by_half_year", lambda a: pangram_by_half(
        pangram_articles(a), pangram_units(a), hs, P.half_population(a.cfg, a.data / "data/census/census.csv")))
    pg["period"] = pg.period.astype(str)
    fig = draw(a, est, pg, journal)
    F.save(fig, a.out, "web_appendix_figure_i2")
    front = est[(est.section == "front") & est.period.isin(hs)]
    n = F.counts(front.n_articles)
    npg = F.counts(pg[pg.n_articles > 0].n_articles)
    last = pg[pg.n_articles > 0].iloc[-1]
    vals = {"fig1_n_mean": n["mean"], "fig1_n_min": n["min"], "fig1_n_max": n["max"], "fig1_pg_n_mean": npg["mean"],
            "fig1_pg_n_min": npg["min"], "fig1_pg_n_max": npg["max"], "fig1_last_year": int(last.period[:4]),
            "fig1_last_half": int(last.period[-1])}
    for col, key in (("articles_any_generated", "fig1_last_pg_articles"),
                     ("sentences_generated", "fig1_last_pg_sentences")):
        if np.isfinite(float(last[col])):
            vals[key] = round(100 * float(last[col]), 1)
    for sec, key in (("front", "fig1_last_front"), ("general_discussion", "fig1_last_gd")):
        r = est[(est.section == sec) & (est.period == last.period)]
        if len(r):
            vals[key] = round(100 * float(r.alpha_mle.iloc[0]), 1)
    fl = F.floor_row(est[est.section == "front"], journal)
    if fl is not None:
        vals["fig1_floor_front"] = round(100 * float(fl.alpha_mle), 1)
    F.write_numbers(a.out, "web_appendix_figure_i2", SCRIPT, vals)
    return pg


if __name__ == "__main__":
    main()
