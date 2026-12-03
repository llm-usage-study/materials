"""Web Appendix Figure WA-I1: the measures of Figure WA-I2 for each journal, by year: one column per journal (JCR, JCP, JMR,
JM, Marketing Science, JAMS, IJRM) and one row per measure.

    python code/web_appendix_figure_i1.py [--data <folder>] [--out <folder>]

Rows, each on one y-axis across the journals:
(a) the distributional estimate for the front of the article (data/estimate/llm_modified_share.csv, the journal's
    own rows, family pooled, all words), with 95 percent intervals from bootstrap samples of articles;
(b) Pangram 4.1: the share of articles with at least one AI-generated window (code/pangram_prevalence.py);
(c) Pangram 4.1: the share of sentences in AI-generated windows (code/pangram_levels.py).
Years: 2022 to 2026, each whole (for the estimate, 2022 is outside every fit). In (b) and (c) each value is the census's share estimated from the articles that Pangram scored
(pangram_prevalence.stratified, the journal's half-years weighted by their articles); a journal and year with every
article scored has an exact value and no interval, and the others a 95 percent interval with the finite-population
correction. A point resting on fewer than THIN scored articles is drawn open. A row with no value in any journal is
left out.
Writes paper/figures/web_appendix_figure_i1.pdf and .png and paper/numbers/web_appendix_figure_i1.json: figwa_j1_thin_n (the threshold),
figwa_j1_n_est_min and _max, figwa_j1_n_pg_min and _max (articles per journal and year in rows a and b, c), and
figwa_j1_n_sampled_min and _max (JAMS and IJRM in rows b and c).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
import pangram_levels as L  # noqa: E402
import pangram_prevalence as P  # noqa: E402

SCRIPT = "code/web_appendix_figure_i1.py"
JOURNALS = [("jcr", "JCR"), ("jcp", "JCP"), ("jmr", "JMR"), ("jm", "JM"), ("mksc", "Marketing Science"),
            ("jams", "JAMS"), ("ijrm", "IJRM")]
YEARS = ["2022", "2023", "2024", "2025", "2026"]
YEAR_LABELS = ["2022", "2023", "2024", "2025", "2026"]   # 2022 whole
ROWS = [("est", "Distributional\nestimate", "#d62728", 0.05),
        ("articles_any_generated", "Pangram 4.1: articles with\nan AI-generated passage", "#1f77b4", 0.1),
        ("sentences_generated", "Pangram 4.1: sentences\nlabeled as AI-generated", "#2ca02c", 0.05)]
THIN = 30
LAUNCH = "#8c564b"


def year_period(date, _launch=None):
    """The year of first online publication from 2022 (2022 whole); earlier dates have no period here."""
    d = str(date or "")
    return d[:4] if d >= "2022-01-01" else None


def estimate(a):
    """The estimate of the front for each journal and year: journal, period, value, lo, hi, n."""
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/llm_modified_share.csv")), dtype={"period": str})
    d = d[(d.section == fc.get("figwa_j1_section", "front")) & (d.family == fc.get("family", "pooled"))
          & (d.vocabulary == fc.get("vocabulary", "all")) & d.journal.isin([j for j, _ in JOURNALS])
          & d.period.isin(YEARS)]
    d = F.estimate_rows(d)
    return pd.DataFrame(dict(journal=d.journal, period=d.period, value=d.alpha_mle, lo=d.lo_article,
                             hi=d.hi_article, n=d.n_articles))


def sentence_parts(u):
    return {"sentences_generated": (float(sum(s == "AI-Generated" for s in u["sent"])), float(len(u["sent"])))}


def pangram(a):
    """Pangram's two measures for each journal and year: journal, period, measure, value, lo, hi, n, n_census. Each
    is the census's share estimated from the scored articles (pangram_prevalence.stratified, strata the journal's
    half-years); lo and hi are empty where Pangram scored every article of that journal and year."""
    F.need(a.data / "data/pangram/items.jsonl")
    census = a.data / "data/census/census.csv"
    arts = [x for x in P.article_table(a.data, a.cfg, census, year_period).values() if x["period"] in YEARS]
    try:
        units = [u for u in L.article_units(a.data, a.cfg, census, year_period, later=True) if u["period"] in YEARS]
    except FileNotFoundError:
        units = []
    pop = P.population(a.cfg, census, year_period)
    rows = []
    for j, _ in JOURNALS:
        for p in YEARS:
            strata = P.strata_of(pop, j, {p})
            for measure, group, parts_of in (
                    ("articles_any_generated", [x for x in arts if x["journal"].lower() == j and x["period"] == p],
                     None),
                    ("sentences_generated", [u for u in units if u["journal"] == j and u["period"] == p],
                     sentence_parts)):
                if not group:
                    continue
                v, lo, hi = P.stratified(group, strata, parts_of)[measure]
                n, big_n, incomplete = P.coverage(group, strata)
                if not incomplete:
                    lo = hi = np.nan
                rows.append(dict(journal=j, period=p, measure=measure, value=v, lo=lo, hi=hi, n=n, n_census=big_n))
    return pd.DataFrame(rows, columns=["journal", "period", "measure", "value", "lo", "hi", "n", "n_census"])


def top_of(values, step):
    v = np.nanmax(np.asarray(values, dtype=float)) if len(values) else np.nan
    if not np.isfinite(v) or v <= 0:
        return step
    return float(np.ceil(v * 1.08 / step) * step)


def draw(est, pg):
    """One row per measure with values, one column per journal; the y-axis shared along a row."""
    F.style()
    data = {"est": est}
    for m in ("articles_any_generated", "sentences_generated"):
        data[m] = pg[pg.measure == m]
    rows = [r for r in ROWS if len(data[r[0]])]
    fig, axes = F.plt.subplots(len(rows), len(JOURNALS), figsize=(F.WIDTH, (38 * len(rows) + 22) * F.MM),
                               sharex=True, sharey="row", squeeze=False)
    x = np.arange(len(YEARS))
    for i, (key, ylabel, col, step) in enumerate(rows):
        d = data[key]
        tops = list(d.hi.dropna()) + list(d.value.dropna())
        for k, (j, name) in enumerate(JOURNALS):
            ax = axes[i, k]
            g = d[d.journal == j].set_index("period").reindex(YEARS)
            ok = g.value.notna().to_numpy()
            ax.axvline(0.5, color=LAUNCH, ls=(0, (4, 3)), lw=0.7, zorder=0)
            if ok.any():
                ax.plot(x[ok], g.value[ok], color=col, lw=0.9, zorder=2)
                if g.lo.notna().any():
                    err = np.vstack([np.clip(g.value - g.lo, 0, None), np.clip(g.hi - g.value, 0, None)])
                    ax.errorbar(x[ok], g.value[ok], yerr=err[:, ok], fmt="none", ecolor=col, elinewidth=0.6,
                                capsize=1.2, capthick=0.6, zorder=2)
                thin = (g.n < THIN).to_numpy() & ok
                ax.plot(x[ok & ~thin], g.value[ok & ~thin], "o", color=col, ms=2.6, zorder=3)
                ax.plot(x[thin], g.value[thin], "o", mfc="white", mec=col, mew=0.7, ms=2.6, zorder=3)
            else:
                ax.text(0.5, 0.5, "not yet\nestimated" if key == "est" else "no articles", transform=ax.transAxes,
                        ha="center", va="center", fontsize=5.5, color="#777777")
            if i == 0:
                ax.set_title(name, fontsize=7, pad=3)
            if k == 0:
                F.percent_axis(ax, ylabel, top=top_of(tops, step))
            ax.set_xlim(-0.5, len(YEARS) - 0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(YEAR_LABELS, fontsize=5.5, rotation=90)   # upright, the years would touch
            ax.tick_params(axis="x", length=2)
        axes[i, 0].text(-0.62, 1.04, "abc"[i], transform=axes[i, 0].transAxes, fontsize=8, fontweight="bold",
                        va="bottom", ha="left")
    # no note in the picture: the open markers, the dashed line and the intervals are said under the
    # figure; the 2022 tick names its months
    fig.tight_layout(h_pad=1.6, w_pad=0.3)   # room between the rows, so no tick label of one row meets the next
    return fig


def counts(s):
    s = pd.Series(s).dropna()
    return (int(s.min()), int(s.max())) if len(s) else (None, None)


def main(argv=None):
    a = F.args(argv, __doc__)
    est = estimate(a)
    pg = F.frame(a, "pangram_shares_by_journal_and_year", pangram)
    pg["period"] = pg.period.astype(str)
    F.save(draw(est, pg), a.out, "web_appendix_figure_i1")
    sampled = F.sampled_journals(a.cfg)
    vals = {"figwa_j1_thin_n": THIN}
    for name, s in (("est", est.n), ("pg", pg[~pg.journal.isin(sampled)].n), ("sampled", pg[pg.journal.isin(sampled)].n)):
        lo, hi = counts(s)
        if lo is not None:
            vals[f"figwa_j1_n_{name}_min"], vals[f"figwa_j1_n_{name}_max"] = lo, hi
    F.write_numbers(a.out, "web_appendix_figure_i1", SCRIPT, vals)


if __name__ == "__main__":
    main()
