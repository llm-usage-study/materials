"""Figure WA-F1: by year after ChatGPT's release, the articles whose text states that AI was used in
writing them, against the articles in which Pangram 4.1 found an AI-generated window and against the distributional
estimate.

    python code/web_appendix_figure_f1.py [--data <folder>] [--out <folder>]

Articles: the research articles that every measure scores (src/common/scored.py), the seven journals. Statements: the
census's ai_statement_kind (census/build_census.py, from census/ai_statements_read.csv, which
census/statements_v2_to_read.py writes from census/ai_statements_v2.csv: every candidate sentence of the whole text of
the article's PDF or publisher XML was read and labelled, and the article takes its highest call). An article states use
for writing when its kind is 'writing'; an article whose highest call is 'translation' is counted apart
(disc_translation_n_<p>), never as writing. An article whose file was never searched (census/STATEMENTS-NOT-SEARCHED.csv,
so ai_statement_kind is empty) is left out of the share and counted apart.

Periods: 'before' (online before ChatGPT's release), each year from 2023 to 2026, and 'after' (every article online
after the release). Pangram: the share of articles with at least one AI-generated window, the census's share estimated
from the scored articles (pangram_prevalence.stratified, journal by half-year), and among those articles the share that
state use for writing (the same weights). The estimate: the share of the front's sentences modified by a language model,
journal 'all' (data/estimate/llm_modified_share.csv; the year's own row, the 'after' row, from 2023, for 'after').

Panels: (a) shares of articles: an AI-generated window (Pangram) and a statement of use for writing; (b) among the
articles with an AI-generated window, the share that state use for writing; (c) the estimate, a share of sentences.

Writes paper/figures/web_appendix_figure_f1.pdf and .png, paper/tables/disclosure.csv and paper/numbers/web_appendix_figure_f1
.json, with, for each period p:
  disc_states_n_<p>, disc_searched_n_<p>, disc_unsearched_n_<p>, disc_states_pct_<p>   statements of use for writing
  disc_translation_n_<p>                          articles whose highest call is use for translation
  disc_<journal>_states_n_<p>, disc_<journal>_searched_n_<p>, disc_<journal>_states_pct_<p>   the same by journal
  disc_pg_gen_pct_<p> (_lo_pct, _hi_pct)          articles with an AI-generated window (Pangram, stratified)
  disc_pg_gen_n_<p>, disc_pg_scored_n_<p>         scored articles with such a window, scored articles
  disc_pg_gen_states_n_<p>                        of the scored articles with such a window, those that state use
  disc_states_among_gen_pct_<p> (_lo_pct, _hi_pct)   that share, stratified (an interval only while incomplete)
  disc_est_pct_<p> (_lo_pct, _hi_pct)             the distributional estimate of the front
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
import pangram_prevalence as P  # noqa: E402
from common import scored  # noqa: E402

SCRIPT = "code/web_appendix_figure_f1.py"
YEARS = ["2023", "2024", "2025", "2026"]
PERIODS = ["before"] + YEARS + ["after"]
GEN = "#1f77b4"
STATE = "#d62728"
EST = "#2ca02c"


def period_of(date, launch):
    d = str(date or "")[:10]
    if not d:
        return None
    if d < launch:
        return "before"
    return d[:4] if d[:4] in YEARS else "after_only"


WORD_CUTS = (20, 50)   # percent of an article's scored words in AI-generated windows


def gen_share(x):
    """The share of an article's scored words (front and general discussion together) in AI-generated windows."""
    return x["gen"] / x["words"] if x["words"] else 0.0


def slug(doi):
    return re.sub(r"[^a-z0-9]", "", str(doi).lower())


def in_period(p, q):
    return q == p or (p == "after" and q != "before")


def statements(a):
    """One row per research article: doi, journal (code), period, searched, states."""
    census = F.need(a.data / "data/census/census.csv")
    arts = scored.articles(a.cfg, census)
    c = pd.read_csv(census, low_memory=False, usecols=lambda x: x in ("doi", "ai_statement_kind", "main_text_held"))
    kind = dict(zip(c.doi.astype(str).str.lower(), c.ai_statement_kind)) if "ai_statement_kind" in c else {}
    # whether the article's text is held: an article not searched either has no file or got its file after the search
    has = (dict(zip(c.doi.astype(str).str.lower(), c.main_text_held.astype(str) == "True"))
           if "main_text_held" in c else {})
    launch = F.cut(a.cfg)   # the cut: every article of 2022 is before
    rows = []
    for doi, x in arts.items():
        k = kind.get(str(x["doi"]).lower())
        rows.append(dict(doi=str(x["doi"]).lower(), journal=x["journal"].lower(),
                         period=period_of(x["date_online"], launch), searched=pd.notna(k),
                         has_file=has.get(str(x["doi"]).lower(), True),
                         states=(str(k) == "writing"), translation=(str(k) == "translation")))
    return pd.DataFrame(rows)


def pangram(a, st):
    """{period: dict} with Pangram's share of articles with an AI-generated window, the counts, and the share of those
    articles that state use for writing."""
    census = a.data / "data/census/census.csv"
    launch = F.cut(a.cfg)   # the cut: every article of 2022 is before
    arts = P.article_table(a.data, a.cfg, census, period_of)
    # article_table's keys are slugs of the DOI ('/' as '_'): compare both on their letters and digits alone
    states = {slug(d) for d in st.doi[st.states]}
    for paper, x in arts.items():
        x["states"] = slug(paper) in states
    pop = P.population(a.cfg, census, period_of)
    out = {}

    def among(x):
        g = float(x["n_gen_win"] > 0)
        return {"states_among_gen": (g * float(x["states"]), g)}
    for p in PERIODS:
        periods = {q for q in {k[1] for k in pop} if q and in_period(p, q)}
        group = [x for x in arts.values() if in_period(p, x["period"])]
        if not group:
            continue
        strata = P.strata_of(pop, None, periods)
        n, big_n, incomplete = P.coverage(group, strata)
        v = P.stratified([dict(x) for x in group], strata)["articles_any_generated"]
        gen = [x for x in group if x["n_gen_win"] > 0]
        r = dict(gen=v, n_scored=n, n_census=big_n, incomplete=incomplete, n_gen=len(gen),
                 n_gen_states=sum(x["states"] for x in gen))
        if gen:
            r["among"] = P.stratified([dict(x) for x in group], strata, among)["states_among_gen"]
        # the stricter groups: articles with more than t percent of their words in AI-generated windows
        for t in WORD_CUTS:
            def heavy_of(x, t=t):
                h = float(gen_share(x) > t / 100)
                return {"heavy": (h, 1.0), "states_among_heavy": (h * float(x["states"]), h)}
            heavy = [x for x in group if gen_share(x) > t / 100]
            r[f"n_heavy{t}"] = len(heavy)
            r[f"n_heavy{t}_states"] = sum(x["states"] for x in heavy)
            res = P.stratified([dict(x) for x in group], strata, heavy_of)
            r[f"heavy{t}"] = res["heavy"]
            if heavy:
                r[f"among_heavy{t}"] = res["states_among_heavy"]
        out[p] = r
    del launch
    return out


def estimate(a):
    f = F.path(a, "data/estimate/llm_modified_share.csv")
    if not f.exists():
        return {}
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(f, dtype={"period": str})
    d = d[(d.section == "front") & (d.family == fc.get("family", "pooled")) & (d.vocabulary == fc.get("vocabulary", "all"))
          & (d.journal == F.pooled_journal(d))]
    d = F.estimate_rows(d)
    out = {}
    for p in YEARS + ["after"]:
        r = d[d.period == p]
        if len(r):
            out[p] = (float(r.alpha_mle.iloc[0]), float(r.lo_article.iloc[0]), float(r.hi_article.iloc[0]))
    return out


def keys(a, st, pg, est):
    # the two cuts, as keys, so that the text never types them
    vals = {"disc_cut_low_pct": WORD_CUTS[0], "disc_cut_high_pct": WORD_CUTS[1]}
    codes = [c.lower() for c, *_ in F.journals(a.cfg)]
    for p in PERIODS:
        g = st[st.period.map(lambda q: in_period(p, q))]
        s = g[g.searched]
        vals[f"disc_states_n_{p}"] = int(s.states.sum())
        vals[f"disc_searched_n_{p}"] = len(s)
        vals[f"disc_unsearched_n_{p}"] = int((~g.searched).sum())
        # of those: no file, and a file obtained after the search for statements was run
        vals[f"disc_unsearched_nofile_n_{p}"] = int((~g.searched & ~g.has_file).sum())
        vals[f"disc_unsearched_late_n_{p}"] = int((~g.searched & g.has_file).sum())
        vals[f"disc_translation_n_{p}"] = int(s.translation.sum())  # counted apart from writing
        if len(s):
            vals[f"disc_states_pct_{p}"] = round(100 * s.states.mean(), 1)
        for j in codes:
            sj = s[s.journal == j]
            vals[f"disc_{j}_states_n_{p}"] = int(sj.states.sum())
            vals[f"disc_{j}_searched_n_{p}"] = len(sj)
            if len(sj):
                vals[f"disc_{j}_states_pct_{p}"] = round(100 * sj.states.mean(), 1)
        if p in pg:
            r = pg[p]
            v, lo, hi = r["gen"]
            vals[f"disc_pg_gen_pct_{p}"] = round(100 * v, 1)
            if r["incomplete"]:
                vals[f"disc_pg_gen_lo_pct_{p}"], vals[f"disc_pg_gen_hi_pct_{p}"] = round(100 * lo, 1), round(100 * hi, 1)
            vals[f"disc_pg_gen_n_{p}"] = r["n_gen"]
            vals[f"disc_pg_scored_n_{p}"] = r["n_scored"]
            vals[f"disc_pg_gen_states_n_{p}"] = r["n_gen_states"]
            if "among" in r:
                v, lo, hi = r["among"]
                vals[f"disc_states_among_gen_pct_{p}"] = round(100 * v, 1)
                if r["incomplete"]:
                    vals[f"disc_states_among_gen_lo_pct_{p}"] = round(100 * lo, 1)
                    vals[f"disc_states_among_gen_hi_pct_{p}"] = round(100 * hi, 1)
            for t in WORD_CUTS:
                vals[f"disc_pg_words{t}_n_{p}"] = r[f"n_heavy{t}"]
                vals[f"disc_pg_words{t}_states_n_{p}"] = r[f"n_heavy{t}_states"]
                v, lo, hi = r[f"heavy{t}"]
                vals[f"disc_pg_words{t}_pct_{p}"] = round(100 * v, 1)
                if r["incomplete"]:
                    vals[f"disc_pg_words{t}_lo_pct_{p}"] = round(100 * lo, 1)
                    vals[f"disc_pg_words{t}_hi_pct_{p}"] = round(100 * hi, 1)
                if f"among_heavy{t}" in r:
                    v, lo, hi = r[f"among_heavy{t}"]
                    vals[f"disc_states_among_words{t}_pct_{p}"] = round(100 * v, 1)
                    if r["incomplete"]:
                        vals[f"disc_states_among_words{t}_lo_pct_{p}"] = round(100 * lo, 1)
                        vals[f"disc_states_among_words{t}_hi_pct_{p}"] = round(100 * hi, 1)
        if p in est:
            v, lo, hi = est[p]
            vals[f"disc_est_pct_{p}"], vals[f"disc_est_lo_pct_{p}"], vals[f"disc_est_hi_pct_{p}"] = (
                round(100 * v, 1), round(100 * lo, 1), round(100 * hi, 1))
    return vals


def table(vals):
    rows = []
    for p in PERIODS:
        rows.append(dict(period=p, states_n=vals.get(f"disc_states_n_{p}"), searched_n=vals.get(f"disc_searched_n_{p}"),
                         unsearched_n=vals.get(f"disc_unsearched_n_{p}"), states_pct=vals.get(f"disc_states_pct_{p}"),
                         translation_n=vals.get(f"disc_translation_n_{p}"),
                         pg_gen_pct=vals.get(f"disc_pg_gen_pct_{p}"), pg_gen_lo=vals.get(f"disc_pg_gen_lo_pct_{p}"),
                         pg_gen_hi=vals.get(f"disc_pg_gen_hi_pct_{p}"), pg_gen_n=vals.get(f"disc_pg_gen_n_{p}"),
                         pg_gen_states_n=vals.get(f"disc_pg_gen_states_n_{p}"),
                         states_among_gen_pct=vals.get(f"disc_states_among_gen_pct_{p}"),
                         est_pct=vals.get(f"disc_est_pct_{p}")))
    return pd.DataFrame(rows)


def draw(vals):
    F.style()
    # (a) across the top, (b) and (c) side by side below: wide enough at 6.5 inches for a count under each year
    fig = F.plt.figure(figsize=(F.WIDTH, 112 * F.MM))
    grid = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    x = np.arange(len(YEARS))
    labels = YEARS

    def series(stem):
        v = np.array([vals.get(f"{stem}_pct_{y}", np.nan) for y in YEARS], dtype=float)
        lo = np.array([vals.get(f"{stem}_lo_pct_{y}", np.nan) for y in YEARS], dtype=float)
        hi = np.array([vals.get(f"{stem}_hi_pct_{y}", np.nan) for y in YEARS], dtype=float)
        return v, lo, hi

    def plot(ax, stem, col, label):
        v, lo, hi = series(stem)
        ok = np.isfinite(v)
        ax.plot(x[ok], v[ok], "o-", color=col, lw=0.9, ms=3, label=label, zorder=3)
        has = ok & np.isfinite(lo)
        if has.any():
            ax.errorbar(x[has], v[has], yerr=np.vstack([v[has] - lo[has], hi[has] - v[has]]), fmt="none", ecolor=col,
                        elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=2)
        return v

    ax = axes[0]
    g = plot(ax, "disc_pg_gen", GEN, "Pangram 4.1: an AI-generated passage")
    s = plot(ax, "disc_states", STATE, "Text states AI use for writing")
    top = np.nanmax(np.r_[g, s, [vals.get(f"disc_pg_gen_hi_pct_{y}", 0) for y in YEARS]])
    ax.set_ylim(0, max(10, np.ceil(top * 1.15 / 10) * 10))
    ax.set_ylabel("Articles (%)")
    ax.legend(loc="upper left", frameon=False, handlelength=1.6)

    ax = axes[1]
    v = plot(ax, "disc_states_among_gen", STATE, None)
    # the scored articles behind each point (those that state use, of those flagged), under each year
    b_labels = [f"{y}\n{vals.get(f'disc_pg_gen_states_n_{y}', 0)}/{vals.get(f'disc_pg_gen_n_{y}', 0)}"
                for y in YEARS]
    ax.set_ylim(0, max(10, np.ceil(np.nanmax(np.r_[v, [vals.get(f"disc_states_among_gen_hi_pct_{y}", 0)
                                                        for y in YEARS]]) * 1.15 / 5) * 5))
    ax.set_ylabel("Articles with an AI-generated\npassage that state use (%)")

    ax = axes[2]
    v = plot(ax, "disc_est", EST, None)
    if np.isfinite(v).any():
        ax.set_ylim(0, max(10, np.ceil(np.nanmax([vals.get(f"disc_est_hi_pct_{y}", 0) for y in YEARS]) * 1.15 / 10) * 10))
    else:
        ax.text(0.5, 0.5, "not yet estimated", transform=ax.transAxes, ha="center", va="center", fontsize=6.5,
                color="#777777")
    ax.set_ylabel("Distributional estimate (%)")

    for i, ax in enumerate(axes):
        ax.set_xticks(x)
        ax.set_xticklabels(b_labels if i == 1 else labels)
        ax.set_xlim(-0.4, len(YEARS) - 0.6)
        ax.text(-0.3 if i else -0.13, 1.04, "abc"[i], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
    fig.tight_layout(w_pad=1.2)
    return fig


def main(argv=None):
    a = F.args(argv, __doc__)

    def compute(a):
        st = statements(a)
        try:
            pg = pangram(a, st)
        except (FileNotFoundError, OSError, SystemExit):
            pg = {}
        return keys(a, st, pg, estimate(a))

    # counts and shares by period only; no row names an article
    vals = F.values(a, "statements_of_use", compute)
    F.save(draw(vals), a.out, "web_appendix_figure_f1")
    d = a.out / "paper" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    table(vals).to_csv(d / "disclosure.csv", index=False)
    F.write_numbers(a.out, "web_appendix_figure_f1", SCRIPT, vals)
    return vals


if __name__ == "__main__":
    main()
