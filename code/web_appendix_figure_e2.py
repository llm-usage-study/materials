"""Figure WA-E2: the frequency of linguistic markers by half-year, 2019 to 2026, as in Liang and colleagues' Fig. 5.

    python code/web_appendix_figure_e2.py [--data <folder>] [--out <folder>]

Reads data/markers/rates.csv (sign, journal, period, section, n_articles, rate per 1,000 words, lo, hi, and band_lo,
band_hi: the 95 percent prediction band projected from the trend before ChatGPT's release) and
data/markers/signs_tested.csv (sign, label, kept). One small panel per marker, all journals together,
in one row of four: the markers kept by the tests first, then markers that failed them (config figures.fig5_signs
names them; by default the first four of each in signs_tested.csv). Frequencies are per million words.
Writes paper/figures/web_appendix_figure_e2.pdf and .png and paper/numbers/web_appendix_figure_e2.json (fig4_n_mean, fig4_n_min, fig4_n_max:
articles per half-year).
"""
import sys
import textwrap
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402

SCRIPT = "code/web_appendix_figure_e2.py"
KEPT, DROPPED = "#d9473b", "#6f6a64"
NCOL = 4   # panels in the row


def truth(v):
    return str(v).strip().lower() in ("true", "1", "yes", "kept")


def chosen(a, tested, d=None):
    """The markers drawn: config figures.fig5_signs, else the first four kept and the first four dropped, among the
    markers found at least once when the rates are given."""
    fc = F.fig_cfg(a.cfg).get("fig5_signs") or {}
    if d is not None:
        found = {s for s, e in d.groupby("sign") if F.marker_found(e)}
        tested = tested[tested.sign.isin(found)]
    kept = [s for s in tested.sign[tested.kept.map(truth)]]
    dropped = [s for s in tested.sign[~tested.kept.map(truth)]]
    return (fc.get("kept") or kept[:4]), (fc.get("dropped") or dropped[:4])


def rows(a):
    fc = F.fig_cfg(a.cfg)
    d = pd.read_csv(F.need(F.path(a, "data/markers/rates.csv")))
    d = d[(d.journal == "all") & (d.section == fc.get("fig5_section", "all")) & (d.sign != "index")]
    F.one_row_per(d, ["sign", "period"])
    # rates.csv gives a rate per 1,000 words, or a statistic's own value (unit "value"); only rates are rescaled
    d = d.copy()
    d["is_rate"] = d["unit"].astype(str).str.lower().ne("value") if "unit" in d.columns else True
    scale = float(fc.get("fig5_per", 1_000_000)) / 1000.0
    for c in ("rate", "lo", "hi", "band_lo", "band_hi"):
        if c in d.columns:
            d[c] = d[c].astype(float).where(~d.is_rate, d[c].astype(float) * scale)
    tested = pd.read_csv(F.need(F.path(a, "data/markers/signs_tested.csv")))
    # only the markers that were counted have rates; the others are listed in Web Appendix table E1 with the reason
    tested = tested[tested.sign.isin(set(d.sign))]
    return d, tested


def draw(a, d, tested):
    F.style()
    hs = F.halves(a.cfg)
    kept, dropped = chosen(a, tested, d)
    labels = F.sign_labels(tested)
    # one row: the kept markers first, then markers that failed the tests until the row has NCOL panels (so the
    # figure never holds an empty row beside one kept marker); the colour says which is which
    row = [(s, KEPT) for s in kept] + [(s, DROPPED) for s in dropped]
    row = row[:max(NCOL, len(kept))]
    ncol = max(len(row), 1)
    fig, axes = F.plt.subplots(1, ncol, figsize=(F.WIDTH, 58 * F.MM), squeeze=False)
    per = float(F.fig_cfg(a.cfg).get("fig5_per", 1_000_000))
    for r, group in enumerate([row]):
        for c in range(ncol):
            ax = axes[r][c]
            s, colour = group[c]
            e = F.on_axis(d[d.sign == s], hs)
            if e.empty:
                raise SystemExit(f"rates.csv has no rows for the marker {s}")
            F.marker_panel(ax, e, a.cfg, hs, colour, ms=2.4, lw=0.9)
            # a long name is wrapped to the panel's width, so that it never runs into the next panel's title
            title = textwrap.fill(str(labels.get(s, s)), 26)
            ax.set_title(title + ("" if e.is_rate.all() else "\n(value, not per words)"), pad=3)
            if c == 0:
                ax.set_ylabel(f"Frequency per\n{per:,.0f} words".replace("1,000,000", "1 million"))
    handles = [F.matplotlib.lines.Line2D([], [], color=KEPT, marker="o", ms=3, lw=0.9, label="Met every criterion"),
               F.matplotlib.lines.Line2D([], [], color=DROPPED, marker="o", ms=3, lw=0.9, label="Did not"),
               F.matplotlib.patches.Patch(color=F.BAND, alpha=0.6, label="Band projected from the trend before ChatGPT")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.72, bottom=0.14, wspace=0.42)
    return fig


def main(argv=None):
    a = F.args(argv, __doc__)
    d, tested = rows(a)
    F.save(draw(a, d, tested), a.out, "web_appendix_figure_e2")
    hs = set(F.halves(a.cfg))
    per_half = d[d.period.isin(hs)].groupby("period")["articles" if "articles" in d.columns else "n_articles"].max()
    n = F.counts(per_half[per_half > 0])   # a half-year with no counted article is not drawn
    F.write_numbers(a.out, "web_appendix_figure_e2", SCRIPT, {"fig4_n_mean": n["mean"], "fig4_n_min": n["min"],
                                                 "fig4_n_max": n["max"]})


if __name__ == "__main__":
    main()
