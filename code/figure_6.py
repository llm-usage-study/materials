"""Figure 6: the distributional estimate for each part of the article, by year (paper/figures/figure_6.png, drawn by
(iii) below); the numbers of (i) and (ii), how much of each article Pangram labels and who states use, are written too.

    python code/figure_6.py [--data <folder>] [--out <folder>]

(i) figure_6_depth: how much of each article Pangram 4.1 marks as AI-generated, by year: the share of articles with
    no AI-generated window, and with under 10 percent, 10 to 50 percent and over 50 percent of their scored words
    (front and general discussion together) in AI-generated windows; stacked bars, each year's shares estimated for the
    census from the scored articles (pangram_prevalence.stratified, strata the journal's half-years).
(ii) figure_6_depth_states: (i) with a second panel: among the articles of each group after ChatGPT's launch, the
    share whose text states AI use for writing (the census's ai_statement_kind 'writing'; an article whose highest
    call is 'translation' is not counted as writing), with the counts.
(iii) figure_6_parts: the distributional estimate for each part of the article (abstract, introduction, conceptual
    background, general discussion) by year, all journals pooled, as Liang and colleagues' supplementary figure by
    section.
Years: 2019 to 2026, each whole. Writes paper/figures/figure_6.pdf and .png and
paper/numbers/figure_6.json.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
import web_appendix_figure_f1 as D  # noqa: E402
import figure_5 as H  # noqa: E402
import pangram_prevalence as P  # noqa: E402

SCRIPT = "code/figure_6.py"
# (key, label, lower bound exclusive, upper bound inclusive) on the share of words in AI-generated windows
GROUPS = [("none", "No AI-generated passage", None, None), ("under10", "Under 10% of the words", 0.0, 0.10),
          ("to50", "10% to 50% of the words", 0.10, 0.50), ("over50", "Over 50% of the words", 0.50, 1.0)]
# light to dark: more of the article marked; the darkest is the figures' colour for AI-generated text
SHADES = ["#e9e4dc", "#f6c9bb", "#e8907a", "#c8372d"]
PARTS = [("abstract", "Abstract", "#d62728"), ("introduction", "Introduction", "#ff7f0e"),
         ("theory", "Conceptual background", "#1f77b4"), ("general_discussion", "General discussion", "#8c564b")]


def group_of(x):
    if x["n_gen_win"] <= 0:
        return "none"
    s = D.gen_share(x)
    for key, _, lo, hi in GROUPS[1:]:
        if lo < s <= hi:
            return key
    return "under10"   # a window with no scored words counted: the smallest group


def depth(a):
    """By year: each group's share of articles (value, lo, hi), the scored articles, and for the years after the
    launch the articles in each group and those that state use."""
    census = a.data / "data/census/census.csv"
    st = D.statements(a)
    states = {D.slug(d) for d in st.doi[st.states]}
    arts = P.article_table(a.data, a.cfg, census, H.year_period)
    pop = P.population(a.cfg, census, H.year_period)
    rows = []
    for p in H.YEARS:
        group = [dict(x) for x in arts.values() if x["period"] == p]
        if not group:
            continue
        strata = P.strata_of(pop, None, {p})

        def parts(x):
            g = group_of(x)
            return {k: (float(g == k), 1.0) for k, *_ in GROUPS}
        res = P.stratified(group, strata, parts)
        n, big_n, incomplete = P.coverage(group, strata)
        for k, *_ in GROUPS:
            v, lo, hi = res[k]
            members = [x for x in group if group_of(x) == k]
            rows.append(dict(period=p, group=k, value=v, lo=lo if incomplete else np.nan,
                             hi=hi if incomplete else np.nan, n=n, n_group=len(members),
                             n_states=sum(D.slug(paper) in states for paper, x in arts.items()
                                          if x["period"] == p and group_of(x) == k)))
    d = pd.DataFrame(rows)
    # the four years from 2023 together, each group's articles and those that state use (counts only), added before
    # the cut so that the totals stay whole
    later = d[d.period.isin(AFTER_YEARS)]
    pooled = later.groupby("group", sort=False)[["n", "n_group", "n_states"]].sum().reset_index()
    pooled["n"] = later.drop_duplicates("period")["n"].sum()
    d = pd.concat([d, pooled.assign(period="after", value=np.nan, lo=np.nan, hi=np.nan)[d.columns]],
                  ignore_index=True)
    return cut_depth(d)


AFTER_YEARS = ["2023", "2024", "2025", "2026"]


def cut_depth(d):
    """No value and no count for a group of fewer than F.MIN_N articles in a year (the year's count n stays): its share,
    interval, article count and count of statements are left empty, the rule of every file of the shared rows."""
    small = (d.n_group > 0) & (d.n_group < F.MIN_N)
    d = d.astype({"n_group": float, "n_states": float})
    d.loc[small, ["value", "lo", "hi", "n_group", "n_states"]] = np.nan
    # the articles that state use within a group: a count under F.MIN_N is left empty too (a known statement and its
    # article's group would otherwise go together)
    d.loc[(d.n_states > 0) & (d.n_states < F.MIN_N), "n_states"] = np.nan
    return d


def draw_depth(dd, with_states):
    F.style()
    if with_states:
        fig, (ax, bx) = F.plt.subplots(1, 2, figsize=(F.WIDTH, 80 * F.MM), gridspec_kw={"width_ratios": [1.9, 1]})
    else:
        fig, ax = F.plt.subplots(figsize=(F.WIDTH, 80 * F.MM))
    years = [p for p in H.YEARS if p in set(dd.period)]
    x = np.arange(len(years))
    bottom = np.zeros(len(years))
    for (k, label, *_), col in zip(GROUPS, SHADES):
        v = dd[dd.group == k].set_index("period").reindex(years).value.fillna(0).to_numpy()
        ax.bar(x, v, bottom=bottom, color=col, width=0.72, label=label, edgecolor="white", linewidth=0.6)
        bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels([H.YEAR_LABELS[H.YEARS.index(p)] for p in years])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(F.matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylabel("Articles")
    ax.axvline(years.index("2023") - 0.5 if "2023" in years else 3.5, color=F.LAUNCH_COLOUR, ls=(0, (4, 3)), lw=0.8)
    handles, labels = ax.get_legend_handles_labels()
    # the launch line is named in the legend, since the bars fill the plot to 100 percent
    launch = F.matplotlib.lines.Line2D([], [], color=F.LAUNCH_COLOUR, ls=(0, (4, 3)), lw=0.8)
    ax.legend(handles[::-1] + [launch], labels[::-1] + ["ChatGPT launch, 30 Nov 2022"], loc="lower left",
              bbox_to_anchor=(0, 1.02), ncol=2 if with_states else 3, frameon=False, fontsize=7, borderaxespad=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if with_states:
        F.panel_letter(ax, "a", x=-0.12, y=1.16)
    if with_states:
        after = dd[dd.period == "after"].set_index("group")[["n_group", "n_states"]].fillna(0)
        keys = [k for k, *_ in GROUPS]
        share = [after.n_states.get(k, 0) / after.n_group.get(k, 1) if after.n_group.get(k, 0) else 0 for k in keys]
        bx.bar(np.arange(4), share, color=SHADES, edgecolor="#8a8a8a", linewidth=0.4, width=0.7)
        for i, k in enumerate(keys):
            bx.text(i, share[i] + 0.004, f"{int(after.n_states.get(k, 0))}/{int(after.n_group.get(k, 0))}",
                    ha="center", va="bottom", fontsize=6.5)
        bx.set_xticks(np.arange(4))
        bx.set_xticklabels(["None", "Under\n10%", "10% to\n50%", "Over\n50%"])
        bx.yaxis.set_major_formatter(F.matplotlib.ticker.PercentFormatter(1, decimals=0))
        bx.set_ylim(0, max(max(share) * 1.3, 0.05))
        bx.set_ylabel("Articles that state\nAI use for writing")
        bx.set_xlabel("Words labeled as AI-generated")
        for s in ("top", "right"):
            bx.spines[s].set_visible(False)
        F.panel_letter(bx, "b", x=-0.3, y=1.16)
        fig.subplots_adjust(left=0.09, right=0.99, top=0.84, bottom=0.17, wspace=0.42)
    else:
        fig.subplots_adjust(left=0.1, right=0.99, top=0.85, bottom=0.12)
    return fig


def parts_rows(a):
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/llm_modified_share.csv")), dtype={"period": str})
    d = d[d.section.isin([p for p, *_ in PARTS]) & (d.family == fc.get("family", "pooled"))
          & (d.vocabulary == "all") & (d.journal == F.pooled_journal(d)) & d.period.isin(H.YEARS)]
    return F.estimate_rows(d)


def parts_numbers(e):
    """The legend's numbers for the figure by part: each part's value and 95 percent interval in 2019, January to
    November 2022 and 2026; the parts highest and lowest in 2026; the fewest and most articles behind a point."""
    vals = {}
    names = {p: n for p, n, _ in PARTS}
    for p in names:
        g = e[e.section == p].set_index("period")
        for per, tag in (("2019", "2019"), ("2022", "2022"), ("2026", "2026")):
            if per in g.index:
                r = g.loc[per]
                vals[f"fig7_{p}_{tag}_pct"] = round(float(r.alpha_mle) * 100, 1)
                vals[f"fig7_{p}_{tag}_lo_pct"] = round(float(r.lo_article) * 100, 1)
                vals[f"fig7_{p}_{tag}_hi_pct"] = round(float(r.hi_article) * 100, 1)
        # the shift above the part's own 2022 value, from the unrounded estimates: only the shift is read as LLM use
        #
        if "2026" in g.index and "2022" in g.index:
            vals[f"fig7_{p}_2026_minus_2022_pts"] = round(
                (float(g.loc["2026"].alpha_mle) - float(g.loc["2022"].alpha_mle)) * 100, 1)
    last =e[e.period == "2026"].sort_values("alpha_mle")
    if len(last):
        vals["fig7_2026_low_part"], vals["fig7_2026_high_part"] = names[last.section.iloc[0]], names[last.section.iloc[-1]]
    if len(e):
        vals["fig7_n_min"], vals["fig7_n_max"] = int(e.n_articles.min()), int(e.n_articles.max())
    return vals


def draw_parts(e):
    F.style()
    fig, ax = F.plt.subplots(figsize=(F.WIDTH, 80 * F.MM))
    x = np.arange(len(H.YEARS))
    ax.axvline(H.LAUNCH_X, color=H.LIANG_LAUNCH, ls=(0, (3, 2)), lw=0.9)
    top = float(e.hi_article.max()) * 1.05
    ax.text(H.LAUNCH_X - 0.12, top * 0.6, "ChatGPT\nlaunch\n30 Nov 2022", ha="right", va="center",
            color=H.LIANG_LAUNCH, fontsize=7.5)
    for sec, name, col in PARTS:
        g = e[e.section == sec].set_index("period").reindex(H.YEARS)
        ok = g.alpha_mle.notna().to_numpy()
        err = np.nan_to_num(np.vstack([g.alpha_mle - g.lo_article, g.hi_article - g.alpha_mle]))[:, ok]
        ax.errorbar(x[ok], g.alpha_mle[ok], yerr=err, fmt="-o", color=col, lw=1.1, ms=3.4, elinewidth=0.5,
                    capsize=2.2, capthick=0.5, label=name)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(F.matplotlib.ticker.MultipleLocator(0.05))   # whole percents: 0%, 5%, 10%
    ax.yaxis.set_major_formatter(F.matplotlib.ticker.FuncFormatter(lambda v, _: f"{round(v * 100):d}%"))
    ax.set_ylabel(F.ALPHA_LABEL)
    H.years_axis(ax)
    ax.legend(loc="upper left", frameon=False)
    # no note in the picture: the error bars are said under the figure; the 2022 tick names its months
    fig.subplots_adjust(left=0.11, right=0.98, top=0.96, bottom=0.14)
    return fig


def main(argv=None):
    a = F.args(argv, __doc__)
    dd = F.frame(a, "pangram_depth_by_year", depth)
    dd["period"] = dd.period.astype(str)
    e = parts_rows(a)
    F.save(draw_parts(e), a.out, "figure_6")
    vals = parts_numbers(e)
    for r in dd[(dd.period == "2026") & dd.value.notna()].itertuples():
        vals[f"fig6_{r.group}_2026_pct"] = round(float(r.value) * 100, 1)
    after = dd[(dd.period == "after") & dd.n_group.notna()].set_index("group")[["n_group", "n_states"]]
    for k, *_ in GROUPS:
        if k in after.index:
            vals[f"fig6_after_{k}_n"] = int(after.loc[k, "n_group"])
            if pd.notna(after.loc[k, "n_states"]):
                vals[f"fig6_after_{k}_states_n"] = int(after.loc[k, "n_states"])
    F.write_numbers(a.out, "figure_6", SCRIPT, vals)


if __name__ == "__main__":
    main()
