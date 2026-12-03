"""Figure 5: the measures for each journal, by year, in three panels.

    python code/figure_5.py [--data <folder>] [--out <folder>]

(a) The distributional estimate of the share of sentences modified by a model, for the abstract, introduction and conceptual background
    (data/estimate/llm_modified_share.csv, the journal's own rows, family pooled, all words), with 95 percent
    intervals from bootstrap samples of articles.
(b) Pangram 4.1: the share of articles with at least one AI-generated passage, estimated for the census from the
    articles that Pangram scored (pangram_prevalence.stratified, the journal's half-years weighted by their
    articles); a 95 percent interval with the finite-population correction where Pangram did not score every article
    of that journal and year, and an exact value elsewhere.
(c) Pangram 4.1: the sentences labeled as AI-generated over all the sentences that Pangram read (abstract,
    introduction, conceptual background and general discussion), pooled over the journal's articles of that year and
    estimated for the census in the same way as (b).
Years: 2019 to 2026, each whole, by year of first online publication (for the estimate, 2019 to 2021 from the fits
that leave that year out, and 2022 outside every fit). A year with no row yet is left out of that journal's line. A point resting on
fewer than THIN articles is drawn open.
One line per journal, the three measures stacked, each journal's 2026 value named at the right. Writes
paper/figures/figure_5.pdf and .png and paper/numbers/figure_5.json.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
import pangram_levels as L  # noqa: E402
import pangram_prevalence as P  # noqa: E402

SCRIPT = "code/figure_5.py"
# each journal with its colour and marker (Okabe and Ito's colours; a marker shape as the second cue)
JOURNALS = [("jcr", "JCR", "#0b4f8a", "o"), ("jcp", "JCP", "#e69f00", "s"), ("jmr", "JMR", "#009e73", "D"),
            ("jm", "JM", "#cc79a7", "^"), ("mksc", "Marketing Science", "#56b4e9", "v"),
            ("jams", "JAMS", "#d55e00", "P"), ("ijrm", "IJRM", "#7b5ea7", "X")]
# every year whole: an article online in December 2022 was written and reviewed before ChatGPT existed
YEARS = ["2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]
YEAR_LABELS = list(YEARS)
LAUNCH_X = 3.5   # between 2022 and 2023
THIN = 30
MEASURES = [("est", "Distributional\nestimate (%)"),
            ("pg", "Articles with an AI-generated\npassage (Pangram 4.1)")]
# the paper's figure: three panels, each titled with a plain statement and its axis in percent
PANELS = [("est", "Sentences written or substantially modified by an LLM (distributional estimate)", "Sentences (%)"),
          ("pg", "Articles with at least one AI-generated passage (Pangram 4.1)", "Articles (%)"),
          ("ps", "Sentences labeled as AI-generated (Pangram 4.1)", "Sentences (%)")]
SHADE = "#f3efe9"
LAUNCH = "#6a6a6a"


def year_period(date, _launch=None):
    """The year of first online publication, from 2019 (2022 whole); earlier dates have no period here."""
    d = str(date or "")
    return d[:4] if d >= "2019-01-01" else None


def estimate(a):
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/llm_modified_share.csv")), dtype={"period": str})
    d = d[(d.section == "front") & (d.family == fc.get("family", "pooled")) & (d.vocabulary == "all")
          & d.journal.isin([j[0] for j in JOURNALS]) & d.period.isin(YEARS)]
    d = F.estimate_rows(d)
    return pd.DataFrame(dict(journal=d.journal, period=d.period, value=d.alpha_mle, lo=d.lo_article,
                             hi=d.hi_article, n=d.n_articles))


def pangram(a):
    """Pangram's share of articles with an AI-generated passage, for each journal and year."""
    F.need(a.data / "data/pangram/items.jsonl")
    census = a.data / "data/census/census.csv"
    arts = [x for x in P.article_table(a.data, a.cfg, census, year_period).values() if x["period"] in YEARS]
    pop = P.population(a.cfg, census, year_period)
    rows = []
    for j, *_ in JOURNALS:
        for p in YEARS:
            group = [x for x in arts if x["journal"].lower() == j and x["period"] == p]
            if not group:
                continue
            strata = P.strata_of(pop, j, {p})
            v, lo, hi = P.stratified(group, strata, None)["articles_any_generated"]
            n, big_n, incomplete = P.coverage(group, strata)
            if not incomplete:
                lo = hi = np.nan
            rows.append(dict(journal=j, period=p, value=v, lo=lo, hi=hi, n=n, n_census=big_n))
    return pd.DataFrame(rows, columns=["journal", "period", "value", "lo", "hi", "n", "n_census"])


def sentence_parts(u):
    return {"sentences_generated": (float(sum(s == "AI-Generated" for s in u["sent"])), float(len(u["sent"])))}


def pangram_sentences(a):
    """Pangram's share of sentences labeled as AI-generated, for each journal and year, estimated for the census in
    the same way as the articles (strata the journal's half-years; an interval only where Pangram scored a sample)."""
    F.need(a.data / "data/pangram/items.jsonl")
    census = a.data / "data/census/census.csv"
    units = [u for u in L.article_units(a.data, a.cfg, census, year_period, later=True) if u["period"] in YEARS]
    pop = P.population(a.cfg, census, year_period)
    rows = []
    for j, *_ in JOURNALS:
        for p in YEARS:
            group = [u for u in units if u["journal"] == j and u["period"] == p]
            if not group:
                continue
            strata = P.strata_of(pop, j, {p})
            v, lo, hi = P.stratified(group, strata, sentence_parts)["sentences_generated"]
            n, big_n, incomplete = P.coverage(group, strata)
            if not incomplete:
                lo = hi = np.nan
            rows.append(dict(journal=j, period=p, value=v, lo=lo, hi=hi, n=n, n_census=big_n))
    return pd.DataFrame(rows, columns=["journal", "period", "value", "lo", "hi", "n", "n_census"])


def series(d, j):
    g = d[d.journal == j].set_index("period").reindex(YEARS)
    return g, g.value.notna().to_numpy()


def top_of(d):
    v = np.nanmax(np.r_[d.value.to_numpy(float), d.hi.to_numpy(float)])
    # the next 5 percent at least 2 points above the highest value or interval, so no whisker touches the frame
    return float(min(1.0, np.ceil((v + 0.02) * 20) / 20))


def spread(ys, gap, ceil=None):
    """Label heights in the order of ys, moved apart so that no two are closer than gap, and, with ceil, none above
    ceil (the labels are pushed down from the top when they would rise above the frame)."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    if ceil is not None:
        for k in range(len(order) - 1, -1, -1):
            b = order[k]
            limit = ceil if k == len(order) - 1 else out[order[k + 1]] - gap
            out[b] = min(out[b], limit)
    return out


def launch(ax, top, label=True):
    ax.axvspan(LAUNCH_X, len(YEARS) - 0.5, color=SHADE, zorder=0, lw=0)
    ax.axvline(LAUNCH_X, color=LAUNCH, ls=(0, (4, 3)), lw=0.9, zorder=1)
    if label:
        ax.text(LAUNCH_X - 0.1, top * 0.97, "ChatGPT launch\n30 Nov 2022", ha="right", va="top", fontsize=7,
                color=LAUNCH)


def percent(ax, top, label):
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(F.matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(F.matplotlib.ticker.FuncFormatter(lambda v, _: f"{round(v * 100):g}%"))
    ax.set_ylabel(label)


def years_axis(ax, labels=True):
    x = np.arange(len(YEARS))
    ax.set_xlim(-0.4, len(YEARS) - 0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(YEAR_LABELS if labels else [])


def draw_lines(data):
    """The paper's figure: one line per journal in each of three panels (the estimate; articles with an AI-generated
    passage; sentences labeled as AI-generated), each journal's 2026 value named at the right."""
    F.style()
    # at most 150 mm tall at 180 mm wide, so at most 137 mm at this width
    fig, axes = F.plt.subplots(3, 1, figsize=(F.WIDTH, 136 * F.MM), sharex=True)
    x = np.arange(len(YEARS))
    for i, (key, title, ylabel) in enumerate(PANELS):
        ax, d = axes[i], data[key]
        ax.set_title(title, loc="left", pad=4, fontsize=7.5)
        top = top_of(d)
        launch(ax, top, label=i == 0)
        ends = []
        for j, name, col, mk in JOURNALS:
            g, ok = series(d, j)
            if not ok.any():
                continue
            ax.plot(x[ok], g.value[ok], color=col, lw=1.8, zorder=3)
            if g.lo.notna().any():
                err = np.vstack([np.clip(g.value - g.lo, 0, None), np.clip(g.hi - g.value, 0, None)])
                ax.errorbar(x[ok], g.value[ok], yerr=err[:, ok], fmt="none", ecolor=col, elinewidth=0.7,
                            capsize=0, zorder=2, alpha=0.8)
            thin = (g.n < THIN).to_numpy() & ok
            ax.plot(x[ok & ~thin], g.value[ok & ~thin], mk, color=col, ms=5.2, mec="white", mew=0.5, zorder=4)
            ax.plot(x[thin], g.value[thin], mk, mfc="white", mec=col, mew=1.1, ms=5.0, zorder=4)
            last = int(np.flatnonzero(ok)[-1])
            ends.append((float(g.value.iloc[last]), f"{name} {g.value.iloc[last] * 100:.0f}%", col, mk, last))
        # the last value of each journal named in a column at the right: a thin leader from the point to the
        # journal's marker, then its name and value; the labels keep the order of the values
        ys = spread([e[0] for e in ends], gap=top * 0.115, ceil=top)
        right = len(YEARS) - 0.6
        for (v, text, col, mk, last), y in zip(ends, ys):
            ax.plot([last + 0.12, right + 0.25], [v, y], color=col, lw=0.6, zorder=1, clip_on=False)
            ax.plot([right + 0.35], [y], mk, color=col, ms=4.4, mec="white", mew=0.4, clip_on=False)
            ax.text(right + 0.5, y, text, ha="left", va="center", fontsize=7, color="#222222")
        percent(ax, top, ylabel)
        years_axis(ax)
        F.panel_letter(ax, "abc"[i], x=-0.1, y=1.1)
    # no note in the picture: the open markers, intervals and the 2022 values are said under the figure
    fig.subplots_adjust(left=0.11, right=0.8, top=0.95, bottom=0.09, hspace=0.4)
    return fig


LIANG = ["#d62728", "#ff7f0e", "#98df8a", "#9467bd", "#1f77b4", "#bcbd22", "#8c564b"]   # his Fig. 1, top to bottom
LIANG_LAUNCH = "#a0442c"


def draw_liang(data):
    """Version A, Liang and colleagues' Fig. 1 as drawn: lines with markers and capped 95 percent intervals, the
    legend inside at the top left in the order of the last values, his colours by that order, the dashed ChatGPT
    line with its label to the left; the estimate above, Pangram below."""
    F.style()
    fig, axes = F.plt.subplots(2, 1, figsize=(F.WIDTH, 150 * F.MM), sharex=True)
    x = np.arange(len(YEARS))
    last = data["est"][data["est"].period == "2026"].set_index("journal").value
    order = sorted(JOURNALS, key=lambda j: -float(last.get(j[0], -1)))
    colour = {j[0]: LIANG[k] for k, j in enumerate(order)}
    for i, (key, ylabel) in enumerate(MEASURES):
        ax, d = axes[i], data[key]
        top = top_of(d)
        ax.axvline(LAUNCH_X, color=LIANG_LAUNCH, ls=(0, (3, 2)), lw=0.9, zorder=1)
        if i == 0:
            ax.text(LAUNCH_X - 0.12, top * 0.62, "ChatGPT\nlaunch\n30 Nov 2022", ha="right", va="center",
                    color=LIANG_LAUNCH, fontsize=7.5)
        for j, name, _, mk in order:
            g, ok = series(d, j)
            if not ok.any():
                continue
            col = colour[j]
            err = np.vstack([np.clip(g.value - g.lo, 0, None), np.clip(g.hi - g.value, 0, None)])
            err = np.nan_to_num(err)[:, ok]
            ax.errorbar(x[ok], g.value[ok], yerr=err, fmt="-", color=col, lw=1.1, elinewidth=0.5, capsize=2.2,
                        capthick=0.6, ecolor=col, zorder=2, label=name)
            thin = (g.n < THIN).to_numpy() & ok
            ax.plot(x[ok & ~thin], g.value[ok & ~thin], "o", color=col, ms=3.4, zorder=3)
            ax.plot(x[thin], g.value[thin], "o", mfc="white", mec=col, mew=1.0, ms=4.0, zorder=3)
        ax.set_ylim(0, top)
        ax.yaxis.set_major_locator(F.matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        # as Liang's axis: '0%' at zero, one decimal elsewhere
        ax.yaxis.set_major_formatter(F.matplotlib.ticker.FuncFormatter(
            lambda v, _: "0%" if abs(v) < 1e-9 else f"{v * 100:.1f}%"))
        ax.set_ylabel(F.ALPHA_LABEL if key == "est" else ylabel)
        years_axis(ax)
        ax.tick_params(axis="x", labelbottom=True, labelrotation=30)   # his labels lean at about 30 degrees
        F.plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
        F.panel_letter(ax, "ab"[i], x=-0.1)
        if i == 0:
            ax.legend(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0.2)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.1, hspace=0.3)
    fig.text(0.13, 0.012, f"* January to November 2022. Open marker: fewer than {THIN} articles. Error bars: 95 "
             "percent intervals.", ha="left", va="bottom", fontsize=6.5, color="#555555")
    return fig


def draw_panels(data):
    """Version 2: one panel per journal, the two measures in each (the estimate dark, Pangram in the accent)."""
    F.style()
    fig, axes = F.plt.subplots(2, 4, figsize=(F.WIDTH, 100 * F.MM), sharex=True, sharey=True)
    x = np.arange(len(YEARS))
    top = max(top_of(data["est"]), top_of(data["pg"]))
    colours = {"est": "#2b2b2b", "pg": "#c8372d"}
    for k, (j, name, *_) in enumerate(JOURNALS):
        ax = axes.flat[k]
        launch(ax, top, label=False)
        for key, _ in MEASURES:
            g, ok = series(data[key], j)
            if not ok.any():
                continue
            col = colours[key]
            ax.plot(x[ok], g.value[ok], color=col, lw=1.6, zorder=3)
            if g.lo.notna().any():
                err = np.vstack([np.clip(g.value - g.lo, 0, None), np.clip(g.hi - g.value, 0, None)])
                ax.errorbar(x[ok], g.value[ok], yerr=err[:, ok], fmt="none", ecolor=col, elinewidth=0.6, capsize=0,
                            zorder=2)
            thin = (g.n < THIN).to_numpy() & ok
            ax.plot(x[ok & ~thin], g.value[ok & ~thin], "o", color=col, ms=3.6, mec="white", mew=0.4, zorder=4)
            ax.plot(x[thin], g.value[thin], "o", mfc="white", mec=col, mew=0.9, ms=3.4, zorder=4)
        ax.set_title(name, pad=3)
        ax.set_ylim(0, top)
        ax.yaxis.set_major_locator(F.matplotlib.ticker.MultipleLocator(0.25))
        ax.yaxis.set_major_formatter(F.matplotlib.ticker.FuncFormatter(lambda v, _: f"{round(v * 100):g}%"))
        ax.set_xlim(-0.5, len(YEARS) - 0.5)
        ax.set_xticks([0, 3, 7])
        ax.set_xticklabels(["2019", "2022*", "2026"])
    key = axes.flat[7]
    key.axis("off")
    key.plot([0.05, 0.25], [0.78, 0.78], color=colours["pg"], lw=1.6)
    key.text(0.3, 0.78, "Articles with an AI-\ngenerated passage\n(Pangram 4.1)", va="center", fontsize=7,
             transform=key.transAxes)
    key.plot([0.05, 0.25], [0.38, 0.38], color=colours["est"], lw=1.6)
    key.text(0.3, 0.38, "Distributional\nestimate (%)", va="center", fontsize=7,
             transform=key.transAxes)
    key.lines[0].set_transform(key.transAxes)
    key.lines[1].set_transform(key.transAxes)
    key.text(0.05, 0.02, "Shaded: after ChatGPT's\nlaunch on 30 Nov 2022", fontsize=6.5, color="#555555",
             transform=key.transAxes)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.14, hspace=0.38, wspace=0.12)
    fig.text(0.08, 0.01, f"* January to November 2022. Open marker: fewer than {THIN} articles.", fontsize=6.5,
             color="#555555")
    return fig


def draw_heat(data):
    """Version 3: journal by year, the value in each cell; the estimate above, Pangram below."""
    F.style()
    fig, axes = F.plt.subplots(2, 1, figsize=(F.WIDTH, 120 * F.MM))
    cmap = F.matplotlib.colors.LinearSegmentedColormap.from_list("rise", ["#fbf7f2", "#f1b9a4", "#c8372d",
                                                                          "#6e1410"])
    for i, (key, ylabel) in enumerate(MEASURES):
        ax, d = axes[i], data[key]
        m = np.full((len(JOURNALS), len(YEARS)), np.nan)
        thin = np.zeros_like(m, dtype=bool)
        for r, (j, *_) in enumerate(JOURNALS):
            g, ok = series(d, j)
            m[r] = g.value.to_numpy(float)
            thin[r] = (g.n < THIN).to_numpy() & ok
        vmax = float(np.nanmax(m))
        ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for r in range(m.shape[0]):
            for c in range(m.shape[1]):
                if np.isnan(m[r, c]):
                    ax.text(c, r, "–", ha="center", va="center", fontsize=7, color="#999999")
                    continue
                dark = m[r, c] > vmax * 0.55
                ax.text(c, r, f"{m[r, c] * 100:.0f}" + ("°" if thin[r, c] else ""), ha="center", va="center",
                        fontsize=7.5, color="white" if dark else "#222222")
        ax.axvline(LAUNCH_X, color="#222222", lw=1.0)
        ax.set_yticks(range(len(JOURNALS)))
        ax.set_yticklabels([n for _, n, *_ in JOURNALS])
        ax.set_xticks(range(len(YEARS)))
        ax.set_xticklabels(YEAR_LABELS)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(ylabel.replace("\n", " ").replace(" (%)", "") + ", percent", loc="left", pad=4)
        F.panel_letter(ax, "ab"[i], x=-0.2, y=1.02)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.95, bottom=0.07, hspace=0.35)
    fig.text(0.18, 0.005, f"* January to November 2022. °: fewer than {THIN} articles. The line marks ChatGPT's "
             "launch on 30 Nov 2022.", fontsize=6.5, color="#555555")
    return fig


def frames(a):
    pg = F.frame(a, "pangram_articles_by_journal_and_year", pangram)
    pg["period"] = pg.period.astype(str)
    ps = F.frame(a, "pangram_sentences_by_journal_and_year", pangram_sentences)
    ps["period"] = ps.period.astype(str)
    return {"est": estimate(a), "pg": pg, "ps": ps}


def year_words(periods):
    """The years in words, in order: '2019, 2020 and 2022'."""
    order = {p: i for i, p in enumerate(YEARS)}
    ys = sorted(periods, key=order.get)
    return ys[0] if len(ys) == 1 else ", ".join(ys[:-1]) + " and " + ys[-1]


def sampled_years(pg):
    """For each journal, the years in which Pangram scored only a sample of its articles (n below n_census), for the
    note under Figure 5: fighl_sampled_<journal> (the years in words, or 'none'), fighl_sampled_<journal>_n (how
    many years), and fighl_sampled_all_years_<journal> (1 when every year is a sample)."""
    out = {}
    for j, *_ in JOURNALS:
        g = pg[pg.journal == j]
        s = g[g.n < g.n_census].period.astype(str).tolist()
        out[f"fighl_sampled_{j}"] = year_words(s) if s else "none"
        out[f"fighl_sampled_{j}_n"] = len(s)
        out[f"fighl_sampled_all_years_{j}"] = int(len(s) == len(g) and len(g) > 0)
    return out


def main(argv=None):
    a = F.args(argv, __doc__)
    data = frames(a)
    F.save(draw_lines(data), a.out, "figure_5")
    vals = {"fighl_thin_n": THIN}
    for key, d in data.items():
        first = d[d.period == "2019"]
        for j, *_ in JOURNALS:
            row = first[first.journal == j]
            if len(row):
                vals[f"fighl_{key}_2019_{j}_pct"] = round(float(row.value.iloc[0]) * 100, 1)
        last = d[d.period == "2026"]
        for j, *_ in JOURNALS:
            row = last[last.journal == j]
            if len(row):
                vals[f"fighl_{key}_2026_{j}_pct"] = round(float(row.value.iloc[0]) * 100, 1)
        # the lowest and highest journal in 2026, by name, for the legend's first sentence
        names = {j: name for j, name, *_ in JOURNALS}
        last = last[last.journal.isin(list(names))].sort_values("value")
        if len(last):
            for end, row in (("low", last.iloc[0]), ("high", last.iloc[-1])):
                vals[f"fighl_{key}_2026_{end}_journal"] = names[row.journal]
                vals[f"fighl_{key}_2026_{end}_pct"] = round(float(row.value) * 100, 1)
        if len(d):
            vals[f"fighl_{key}_n_min"], vals[f"fighl_{key}_n_max"] = int(d.n.min()), int(d.n.max())
    vals.update(sampled_years(data["pg"]))
    F.write_numbers(a.out, "figure_5", SCRIPT, vals)


if __name__ == "__main__":
    main()
