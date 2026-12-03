"""Web Appendix Figure WA-D3: the estimate of the pooled figure after subtracting the false-positive rate.

    python code/web_appendix_figure_d3.py [--data <folder>] [--out <folder>]

The distributional estimate reads some share on text that no model wrote. Its false-positive rate, in Liang and
colleagues' term, is the estimate on the articles outside every fit, online in 2022, before
ChatGPT's release (period '2022', all journals, the same section, family and vocabulary as Figure 2a). Each
journal's estimate by half-year is drawn after subtracting that rate; the interval is shifted by the same amount, so it
does not include the uncertainty of the rate itself.
Writes paper/figures/web_appendix_figure_d3.pdf and .png, and paper/numbers/web_appendix_figure_d3.json: the false-positive rate in
percent with its interval (wa_floor_pct, wa_floor_lo_pct, wa_floor_hi_pct), and for each part of the article the
estimate minus its false-positive rate in percentage points, by year after the release
(estimate_<part>_<year>_minus_fp_pts).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402

SCRIPT = "code/web_appendix_figure_d3.py"


def rows(a):
    """Figure 2a's rows, each minus the false-positive rate, and the row of the false-positive rate."""
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/llm_modified_share.csv")))
    d = d[(d.section == fc.get("fig1_section", "front")) & (d.family == fc.get("family", "pooled"))
          & (d.vocabulary == fc.get("vocabulary", "all"))]
    d = F.estimate_rows(d)
    pooled = F.pooled_journal(d)   # Figure 2a's journal
    floor = d[(d.journal == pooled) & (d.period == "2022")]
    if len(floor) != 1:
        raise SystemExit(f"llm_modified_share.csv has no floor row (journal {pooled}, period 2022) for "
                         f"section {fc.get('fig1_section', 'front')}")
    # each journal's points minus that journal's own estimate of 2022, as the Results read each journal
    own = d[d.period == "2022"].set_index("journal").alpha_mle
    est = d[d.period.isin(F.halves(a.cfg)) & d.journal.isin(own.index)].copy()
    missing = sorted({j for j, *_ in F.journals(a.cfg)} - set(own.index))
    if missing:
        raise SystemExit(f"llm_modified_share.csv has no 2022 row for {', '.join(missing)}")
    f = est.journal.map(own)
    for c in ("alpha_mle", "lo_article", "hi_article"):
        est[c] = est[c] - f
    return est, floor.iloc[0], d


def journal_keys(a, d):
    """Each journal's own false-positive rate (its estimate of 2022) and its lowest and highest yearly estimate of
    2019 to 2022: wa_floor_<j>_pct, est_<j>_pre_min_pct, est_<j>_pre_min_year, est_<j>_pre_max_pct,
    est_<j>_pre_max_year."""
    out = {}
    for j, *_ in F.journals(a.cfg):
        g = d[(d.journal == j) & d.period.astype(str).isin(["2019", "2020", "2021", "2022"])]
        out[f"wa_floor_{j}_pct"] = round(float(g[g.period == "2022"].alpha_mle.iloc[0]) * 100, 1)
        lo, hi = g.loc[g.alpha_mle.idxmin()], g.loc[g.alpha_mle.idxmax()]
        out[f"est_{j}_pre_min_pct"] = round(float(lo.alpha_mle) * 100, 1)
        out[f"est_{j}_pre_min_year"] = str(lo.period)
        out[f"est_{j}_pre_max_pct"] = round(float(hi.alpha_mle) * 100, 1)
        out[f"est_{j}_pre_max_year"] = str(hi.period)
    return out


def draw(a, est):
    F.style()
    hs = F.halves(a.cfg)
    js = F.journals(a.cfg)
    fig, ax = F.plt.subplots(1, 1, figsize=(F.WIDTH, 70 * F.MM))
    off = {code: (i - (len(js) - 1) / 2) * 0.07 for i, (code, *_) in enumerate(js)}
    for code, label, col, mk in js:
        d = F.on_axis(est[est.journal == code], hs)
        F.errorbar(ax, d.x + off[code], d.alpha_mle, d.lo_article, d.hi_article, col, mk,
                   label=label if len(d) else None)
    ax.axhline(0, color="#888888", lw=0.6, zorder=0)
    F.launch_line(ax, a.cfg, hs, text=True)
    F.period_axis(ax, hs)
    low = float(np.nanmin(est.lo_article)) if len(est) else 0.0
    F.percent_axis(ax, label="Distributional estimate\nminus the journal's\nestimate of 2022", bottom=min(0.0, low * 1.15))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=7, handlelength=1.6, borderaxespad=0,
              frameon=False, columnspacing=1.2)
    F.year_axis(ax, hs)
    return fig


# each year after the cut and 'after', every article online from config cut on (src/estimate/step.py, AFTER)
YEARS_AFTER = ["2023", "2024", "2025", "2026", "after"]


def minus_fp(a):
    """For each part of the article and each year after the release (and the whole period after it, 'after'): the
    estimate minus that part's false-positive rate, in percentage points, all journals pooled, as Liang and colleagues
    report the increase after subtracting the false positive rate. Keys estimate_<part>_<year>_minus_fp_pts."""
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/estimate/llm_modified_share.csv")), dtype={"period": str})
    d = d[(d.family == fc.get("family", "pooled")) & (d.vocabulary == fc.get("vocabulary", "all"))
          & (d.journal == F.pooled_journal(d))]
    d = F.estimate_rows(d)
    out = {}
    for part in sorted(d.section.unique()):
        s = d[d.section == part]
        fp = F.floor_row(s, F.pooled_journal(d))
        if fp is None:
            continue
        for p in YEARS_AFTER:
            r = s[s.period == p]
            if len(r) == 1:
                out[f"estimate_{part}_{p}_minus_fp_pts"] = round(
                    100 * (float(r.alpha_mle.iloc[0]) - float(fp.alpha_mle)), 1)
    return out


def main(argv=None):
    a = F.args(argv, __doc__)
    est, floor, d = rows(a)
    F.save(draw(a, est), a.out, "web_appendix_figure_d3")
    F.write_numbers(a.out, "web_appendix_figure_d3", SCRIPT, {
        "wa_floor_pct": round(float(floor.alpha_mle) * 100, 2),
        "wa_floor_lo_pct": round(float(floor.lo_article) * 100, 2),
        "wa_floor_hi_pct": round(float(floor.hi_article) * 100, 2), **minus_fp(a), **journal_keys(a, d)})


if __name__ == "__main__":
    main()
