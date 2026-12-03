"""Figure 4: the distributional estimate of Liang and colleagues (2025) against the adapted estimate, on human text and
on text whose share of LLM sentences is known.

    python code/figure_4.py [--keys <estimate_variants.json>] [--outer <estimate_outer.json>]
                                        [--out <folder>]

The whole figure comes from paper/numbers/estimate_variants.json, in which both estimates rest on the same fit
(ev_fit_start_year to ev_fit_end_year) and differ only by the changes A to E; it reads no run of data/estimate.
(a) Each journal's estimate on its articles of 2021 and of 2022, both outside the fit and written before ChatGPT's
release, so that the true share is zero, and the seven journals together in the bottom row: the estimate of Liang
and colleagues (ev_original_<year>_<j>_pct) and the adapted estimate (ev_<ADAPTED_VERSION>_<year>_<j>_pct;
code/figstyle.py names its code), with their 95% intervals (_lo_pct, _hi_pct). For the adapted estimate in
2021, the interval is the outer bootstrap's, which refits the
word frequencies and the rescaling on each sample (ev_outer_2021_<j>_lo_pct and _hi_pct in
paper/numbers/estimate_outer.json), where it exists. A missing key is refused.
(b) The estimate on mixes of 2021 human sentences and LLM sentences at known shares, both estimates, each journal's
point (ev_<v>_mix_<j>_<s>_pct) and the mean over the seven journals (ev_<v>_mix_<s>_pct), with the line on which the
estimate equals the known share; from paper/numbers/estimate_variants.json.

The years are ev_select_year and ev_confirm_year; the known shares are read from the keys' names. Writes
paper/figures/figure_4.pdf and .png, and paper/numbers/figure_4.json: the lowest and the highest known
share of the mixes (fest_share_min_pct, fest_share_max_pct) and their number (fest_shares_n), for the legend.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402

KEYS = "data/estimates/estimate_comparison.json"
OUTER = "data/estimates/estimate_comparison_intervals.json"
SCRIPT = "code/figure_4.py"
ADAPTED_VERSION = F.ADAPTED_VERSION   # the chosen version, named once in code/figstyle.py
VERSIONS = [("original", "Liang et al. (2025)", "#c8372d", "o"),
            (ADAPTED_VERSION, "Adapted estimate", "#2a9d8f", "s")]
ALL = ("all", "The seven journals\ntogether")
YEAR_KEYS = ("ev_select_year", "ev_confirm_year")   # the two years outside the fit


def read_keys(f):
    f = Path(f)
    if not f.exists():
        raise SystemExit(f"{f} does not exist")
    d = json.loads(f.read_text(encoding="utf-8"))
    return {k: (v.get("value") if isinstance(v, dict) else v) for k, v in d.items()}


def num(k, ev):
    v = ev.get(k)
    return None if v in (None, "") else float(v)


def points(a, ev, outer, years):
    """{version: {(journal, year): (estimate, lo, hi)}} in percent for the seven journals and the seven together, from
    the keys; the adapted version's 2021 interval from the outer bootstrap where it has the group."""
    codes = [j["code"].lower() for j in a.cfg["journals"]] + [ALL[0]]
    ver = outer.get("ev_outer_version")
    if ver not in (None, "") and str(ver).lower().replace("+", "") != ADAPTED_VERSION:
        raise SystemExit(f"estimate_outer.json is the outer bootstrap of version {ver}, not of the chosen version "
                         f"{ADAPTED_VERSION} (figstyle.ADAPTED_VERSION): its intervals cannot go around these points")
    out, missing = {}, []
    for v, *_ in VERSIONS:
        out[v] = {}
        for y in years:
            for j in codes:
                p, q = f"ev_{v}_{y}_{j}", f"ev_outer_{y}_{j}"
                lo_hi = (q + "_lo_pct", q + "_hi_pct", outer) if v == ADAPTED_VERSION and num(q + "_lo_pct", outer) is not None \
                    else (p + "_lo_pct", p + "_hi_pct", ev)
                vals = (num(p + "_pct", ev), num(lo_hi[0], lo_hi[2]), num(lo_hi[1], lo_hi[2]))
                if None in vals:
                    missing.append(p)
                out[v][(j, y)] = vals
    if missing:
        raise SystemExit(f"estimate_variants.json has no estimate or interval for {sorted(set(missing))}")
    return out


def journal_rows(cfg):
    return [(j["code"].lower(), F.journal_label(j)) for j in cfg["journals"]] + [ALL]


def shares(ev):
    """The known shares of the mixes, in percent, from the names of the keys ev_<v>_mix_<s>_pct."""
    found = {}
    for v, *_ in VERSIONS:
        found[v] = sorted(int(m.group(1)) for k in ev if (m := re.fullmatch(rf"ev_{v}_mix_(\d+)_pct", k)))
    if not found[VERSIONS[0][0]] or len({tuple(s) for s in found.values()}) != 1:
        raise SystemExit(f"estimate_variants.json has no common known shares for the mixes: {found}")
    return found[VERSIONS[0][0]]


def mix_points(ev, v, cfg, s):
    """Each journal's estimate on the mix of known share s, in percent."""
    return [x for j in cfg["journals"] if (x := num(f"ev_{v}_mix_{j['code'].lower()}_{s}_pct", ev)) is not None]


def draw(a, ev, outer):
    F.style()
    years = [str(int(num(k, ev))) for k in YEAR_KEYS]
    rows = journal_rows(a.cfg)
    pts = points(a, ev, outer, years)
    ss = shares(ev)
    fig = F.plt.figure(figsize=(F.WIDTH, 80 * F.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.35)
    axa = [fig.add_subplot(gs[0, 0])]
    axa.append(fig.add_subplot(gs[0, 1], sharey=axa[0]))
    axb = fig.add_subplot(gs[0, 2])

    # (a) one row per journal, the seven together set apart at the bottom
    y = np.arange(len(rows), dtype=float)
    y[-1] += 0.6
    hi_all = []
    for ax, yr in zip(axa, years):
        for i, (v, label, col, mk) in enumerate(VERSIONS):
            off = -0.17 if i == 0 else 0.17
            for r, (c, _) in zip(y, rows):
                mid, lo, hi = pts[v][(c, yr)]
                ax.plot([lo, hi], [r + off] * 2, color=col, lw=0.8, alpha=0.8, solid_capstyle="butt")
                ax.plot([mid], [r + off], marker=mk, ms=3.6, color=col, mec="white", mew=0.4, lw=0,
                        label=label if (r == y[0] and yr == years[0]) else None, zorder=3)
                hi_all += [hi, mid]
        ax.axvline(0, color="#888888", lw=0.6, zorder=0)
        ax.set_title(f"Articles of {yr}", loc="left")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    top = max(hi_all) * 1.08
    for ax in axa:
        ax.set_xlim(-top * 0.04, top)
        ax.xaxis.set_major_locator(F.matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(F.matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    axa[0].set_yticks(y)
    axa[0].set_yticklabels([lab for _, lab in rows])
    axa[0].set_ylim(y[-1] + 0.7, -0.7)
    F.plt.setp(axa[1].get_yticklabels(), visible=False)
    axa[0].set_xlabel("Estimate on articles written before ChatGPT's release")
    axa[0].xaxis.set_label_coords(1.09, -0.1)
    F.panel_letter(axa[0], "a", x=-0.02, y=1.03)

    # (b) the estimate against the known share
    lim = max(max(ss), max(max(mix_points(ev, v, a.cfg, s) or [0]) for v, *_ in VERSIONS for s in ss)) * 1.08
    xmax = max(ss) * 1.08   # the x axis ends just past the largest known share; the y axis keeps every estimate
    axb.plot([0, xmax], [0, xmax], color="#888888", lw=0.7, ls=(0, (3, 2)), zorder=0)
    for i, (v, label, col, mk) in enumerate(VERSIONS):
        dx = (-0.5 if i == 0 else 0.5)
        for s in ss:
            p = mix_points(ev, v, a.cfg, s)
            axb.plot([s + dx] * len(p), p, marker=mk, ms=2.2, lw=0, color=col, alpha=0.35, mew=0, zorder=2)
        mean = [num(f"ev_{v}_mix_{s}_pct", ev) for s in ss]
        axb.plot([s + dx for s in ss], mean, marker=mk, ms=3.8, lw=1.0, color=col, mec="white", mew=0.4, zorder=3)
    axb.set_xlim(-xmax * 0.04, xmax)
    axb.set_ylim(-lim * 0.04, lim)
    axb.set_xticks([s for s in ss if s % 10 == 0])
    axb.set_xticks(ss, minor=True)
    axb.yaxis.set_major_locator(F.matplotlib.ticker.MultipleLocator(10))
    for axis in (axb.xaxis, axb.yaxis):
        axis.set_major_formatter(F.matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    axb.set_xlabel("Known share of LLM sentences")
    axb.set_ylabel("Estimate")
    axb.set_title(f"Mixes of human sentences of {years[0]} and LLM sentences", loc="left")
    F.panel_letter(axb, "b", x=-0.16, y=1.03)

    handles, labels = axa[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               handlelength=1.2, columnspacing=2.0)
    return fig


def _opt(argv, name):
    if name not in argv:
        return None
    i = argv.index(name)
    v = argv[i + 1]
    del argv[i:i + 2]
    return v


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    keys, outer = _opt(argv, "--keys"), _opt(argv, "--outer")
    a = F.args(argv, __doc__)
    ev = read_keys(keys or a.data / KEYS)
    ou = read_keys(outer or a.data / OUTER)
    files = F.save(draw(a, ev, ou), a.out, "figure_4")
    ss = shares(ev)
    F.write_numbers(a.out, "figure_4", SCRIPT, {"fest_share_min_pct": min(ss), "fest_share_max_pct": max(ss),
                                                        "fest_shares_n": len(ss)})
    return files


if __name__ == "__main__":
    main()
