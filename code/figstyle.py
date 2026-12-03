"""What every figure script shares: the style of Liang and colleagues' figures (Nature Human Behaviour 9, 2025), the
half-year axis, the line at ChatGPT's release, the file paths, and the writing of each script's numbers.

Each figure script runs as
    python code/figure_<n>.py [--data <folder>] [--out <folder>]
and reads its inputs under --data (the repository by default) and config/study.yaml, and writes
    <out>/paper/figures/figure_<n>.pdf and .png
    <out>/paper/numbers/figure_<n>.json      one key per number, each with its value and the script's path
code/build_numbers.py joins the numbers into paper/numbers.json.
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# the version of the distributional estimate that the fixed rule on the choice year chose (H16, Dec 3, 7:52 AM
# Central: A+B+C+D+E); its keys are ev_<ADAPTED_VERSION>_* and ss_<ADAPTED_VERSION>_*
ADAPTED_VERSION = "abcde"
sys.path.insert(0, str(ROOT / "src"))
from common import settings as S  # noqa: E402

MM = 1 / 25.4
WIDTH = 6.5 * 25.4 * MM  # JMR's text width on a portrait page, 6.5 inches (165 mm)

# One colour and one marker for each journal, in the order of config/study.yaml. The order of the colours was checked
# for colour-blind readers (every adjacent pair is distinct for deutan, protan and tritan vision; Dec 2, 2026, seven
# journals). Some pairs that are not adjacent are close, so every journal also has its own marker.
JOURNAL_COLOURS = ["#c8372d", "#2f6fb0", "#c97a1e", "#7b52a6", "#3f9e5a", "#d6409f", "#8a6a00"]
JOURNAL_MARKERS = ["o", "s", "D", "^", "v", "P", "X"]

# The light and dark shades of a pair, as in Liang and colleagues' Fig. 3.
PAIRS = {"peach": ("#f6c49b", "#d9473b"), "lilac": ("#cdb8e0", "#8e5ea8"), "teal": ("#a3d9cc", "#2a9d8f")}

LAUNCH_COLOUR = "#8b1a1a"
ALPHA_LABEL = "Distributional\nestimate"


def style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.grid": False,
        "legend.frameon": False,
        "errorbar.capsize": 1.6,
    })


def args(argv, doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--data", default=str(ROOT), help="the folder that holds data/ (the repository by default)")
    p.add_argument("--out", default=str(ROOT), help="the folder under which paper/figures and paper/numbers are written")
    p.add_argument("--config", default=None, help="config/study.yaml by default")
    p.add_argument("--export", default=None,
                   help="also write the rows that each figure or table is drawn from into this folder")
    a = p.parse_args(argv)
    a.data, a.out = Path(a.data), Path(a.out)
    a.export = Path(a.export) if a.export else None
    a.cfg = S.load(a.config)
    return a


ESTIMATES = "data/estimates"
# The files of results that the figures read, and their names in the shared materials' data/estimates/.
SHARED_NAMES = {"data/estimate/llm_modified_share.csv": "llm_modified_share.csv",
                "data/estimate/validation.csv": "validation.csv",
                "data/estimate/article_characteristics.csv": "article_characteristics.csv",
                "data/edited/scores.csv": "edited_text_detection.csv",
                "data/markers/rates.csv": "marker_rates.csv",
                "data/markers/signs_tested.csv": "markers.csv"}


# THE ONE PLACE FOR THE DISTRIBUTIONAL ESTIMATE'S FILES. ESTIMATE_DIR is the folder of the run that every table and
# figure draws: "data/estimate" for the run of Liang and colleagues' version, "data/estimate/adapted" for the adapted
# version. The scripts name each file by its path in data/estimate; the run's folder holds llm_modified_share.csv,
# validation.csv, edited.csv and article_characteristics.csv with the same columns. If a run names its columns differently, add {its name: the scripts' name} to ESTIMATE_COLUMNS (the
# scripts use section, family, vocabulary, journal, period, left_out, n_articles, alpha_mle, lo_article, hi_article).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimate_dir import ESTIMATE_DIR  # noqa: E402  set in code/estimate_dir.py (RLUM_ESTIMATE_DIR for a trial run)
ESTIMATE_FILES = {f"data/estimate/{n}": f"{ESTIMATE_DIR}/{n}"
                  for n in ("llm_modified_share.csv", "validation.csv", "edited.csv", "article_characteristics.csv")}
ESTIMATE_COLUMNS = {}


# The outer bootstrap of the paper's run: each draw refits the word frequencies and
# the rescaling. Where this file gives a group's interval, it replaces the run's lo_article and hi_article (whose
# bootstrap keeps the fit fixed), so that every figure and table that reads the run draws it. Its keys:
#   est_outer_version                                 the version (as ADAPTED_VERSION, case and "+" ignored)
#   est_outer_fit_start_year, est_outer_fit_end_year  the years of the run's fit
#   est_outer_draws                                   the number of draws
#   est_outer_<period>_<journal>_lo_pct, _hi_pct      the front (abstract, introduction and conceptual background)
#   est_outer_<section>_<period>_<journal>_lo_pct, _hi_pct   another section
# all for the three families pooled and every word; journal is a code or "all". The file is refused unless its version
# is ADAPTED_VERSION and its version and fit are those of the run's counts.json.
OUTER_FILE = "paper/numbers/estimate_refit_outer.json"
SECTIONS_OUTER = ("abstract", "introduction", "theory", "general_discussion", "front")


def _version(v):
    return str(v or "").lower().replace("+", "").replace(" ", "")


def outer_intervals(root):
    """{(section, period, journal): (lo, hi)} as shares, from OUTER_FILE under root; {} when the file is absent.
    Refuses a file of another version or fit than the run's."""
    import json as _json
    if os.environ.get("RLUM_OUTER_FILE", "").lower() == "none":   # a rehearsal on a run without its outer bootstrap
        return {}
    f = Path(root) / OUTER_FILE
    if not f.exists():
        return {}
    k = {n: (v.get("value") if isinstance(v, dict) else v) for n, v in _json.loads(f.read_text(encoding="utf-8")).items()}
    c = Path(root) / ESTIMATE_DIR / "counts.json"
    run = _json.loads(c.read_text(encoding="utf-8")) if c.exists() else {}
    fit = f"{k.get('est_outer_fit_start_year')} to {k.get('est_outer_fit_end_year')}"
    import re as _re
    ys = _re.findall(r"\d{4}", str(run.get("fit", "")))   # "2019 and 2020", "2019 to 2021"
    run_fit = f"{ys[0]} to {ys[-1]}" if ys else ""
    problems = []
    if _version(k.get("est_outer_version")) != _version(ADAPTED_VERSION):
        problems.append(f"its version is {k.get('est_outer_version')!r}, the chosen version {ADAPTED_VERSION!r}")
    if _version(run.get("version")) != _version(ADAPTED_VERSION):
        problems.append(f"the run in {ESTIMATE_DIR} is version {run.get('version')!r}, the chosen version "
                        f"{ADAPTED_VERSION!r}")
    if run_fit != fit:
        problems.append(f"its fit is {fit}, the run's fit {run.get('fit')!r}")
    if problems:
        raise SystemExit(f"{OUTER_FILE} cannot give the run's intervals: " + "; ".join(problems))
    out = {}
    pat =_re.compile(r"est_outer_(?:(" + "|".join(SECTIONS_OUTER) + r")_)?(\d{4}\w*)_([a-z]+)_lo_pct")
    for n in k:
        m = pat.fullmatch(n)
        if m and k.get(n.replace("_lo_pct", "_hi_pct")) not in (None, ""):
            out[(m.group(1) or "front", m.group(2), m.group(3))] = (float(k[n]) / 100,
                                                                    float(k[n.replace("_lo_pct", "_hi_pct")]) / 100)
    return out


def source(root, rel):
    """The file that the scripts' path rel stands for, under root: ESTIMATE_FILES's file for an estimate file, with
    its columns renamed by ESTIMATE_COLUMNS and, for llm_modified_share.csv, the outer bootstrap's intervals in place
    of the run's where OUTER_FILE gives them (a copy under the temporary folder); any other rel as it is."""
    f = Path(root) / ESTIMATE_FILES.get(rel, rel)
    outer = outer_intervals(root) if rel == "data/estimate/llm_modified_share.csv" and f.exists() else {}
    if rel not in ESTIMATE_FILES or not (ESTIMATE_COLUMNS or outer) or not f.exists():
        return f
    import hashlib
    import json as _json
    import tempfile
    st = f.stat()
    o = Path(root) / OUTER_FILE
    ost = f"{o.stat().st_size}|{o.stat().st_mtime_ns}" if outer else ""
    key = hashlib.sha256(f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}|{_json.dumps(ESTIMATE_COLUMNS, sort_keys=True)}"
                         f"|{ost}".encode()).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / "rlum-estimate" / f"{Path(rel).stem}-{key}.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        d = pd.read_csv(f, dtype=str, keep_default_na=False).rename(columns=ESTIMATE_COLUMNS)
        if outer:
            left = d.left_out.str.lower() == "true" if "left_out" in d.columns else False
            for i in d.index[(d.family == "pooled") & (d.vocabulary == "all") & ~left]:
                iv = outer.get((d.at[i, "section"], d.at[i, "period"], d.at[i, "journal"]))
                if iv:
                    d.at[i, "lo_article"], d.at[i, "hi_article"] = repr(iv[0]), repr(iv[1])
        tmp = out.with_suffix(f".{dt.datetime.now().timestamp():.0f}.tmp")
        d.to_csv(tmp, index=False)
        tmp.replace(out)
    return out


def from_estimates(a):
    """True when the article-level files are absent (the shared materials): every figure and table is then drawn
    from the rows in data/estimates/."""
    return not (a.data / "data/census/census.csv").exists()


def path(a, rel):
    """The input file rel (such as data/estimate/validation.csv) under --data, or its copy in data/estimates/ in the
    shared materials. A file of estimates by group comes with no value for a group of fewer than MIN_N articles or
    paragraphs (cut_small), in both cases, so that no value describes one or a few articles."""
    if from_estimates(a) and rel in SHARED_NAMES:
        return a.data / ESTIMATES / SHARED_NAMES[rel]   # cut when the shared materials were built
    f = source(a.data, rel)
    return cut_copy(f, CUT_COLUMNS[rel]) if rel in CUT_COLUMNS and f.exists() else f


# No value is given for a group of fewer than MIN_N articles (or edited paragraphs); its count stays, and its cells
# print SMALL[count column], in the shared rows and in our own tables and figures alike.
MIN_N = 5
CUT_COLUMNS = {"data/estimate/llm_modified_share.csv": "n_articles",
               "data/estimate/article_characteristics.csv": "n_articles",
               "data/edited/scores.csv": "n_paragraphs",
               "data/markers/rates.csv": "articles"}
VALUE_COLUMNS = ["alpha_mle", "lo_article", "hi_article", "mid_sentence", "lo_sentence", "hi_sentence", "value", "lo", "rate",
                 "hi", "band_lo", "band_hi"]
SMALL = {"n_articles": f"fewer than {MIN_N} articles", "n_paragraphs": f"fewer than {MIN_N} paragraphs",
         "articles": f"fewer than {MIN_N} articles"}
SMALL_NOTE = (f" A cell for fewer than {MIN_N} articles (or paragraphs) gives no value, so that no value describes "
              "one or a few articles.")


def is_small(n):
    return n is not None and not pd.isna(n) and float(n) < MIN_N


def cut_small(d, ncol):
    """d read as text: the value columns emptied on every row whose count ncol is below MIN_N; every other cell is
    kept exactly as written."""
    if ncol not in d.columns:
        return d
    small = pd.to_numeric(d[ncol], errors="coerce") < MIN_N
    d = d.copy()
    for c in VALUE_COLUMNS:
        if c in d.columns:
            d.loc[small, c] = ""
    return d


def cut_copy(f, ncol):
    """A copy of f with cut_small applied, under the temporary folder, named by f's path, size and time."""
    import hashlib
    import tempfile
    st = Path(f).stat()
    key = hashlib.sha256(f"{Path(f).resolve()}|{st.st_size}|{st.st_mtime_ns}|{MIN_N}".encode()).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / "rlum-cut" / f"{Path(f).stem}-{key}.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        tmp = out.with_suffix(f".{dt.datetime.now().timestamp():.0f}.tmp")
        cut_small(d, ncol).to_csv(tmp, index=False)
        tmp.replace(out)
    return out


def frame(a, name, compute):
    """The rows named `name` that a figure or table is drawn from: computed from the article-level files by
    compute(a), or read from data/estimates/<name>.csv when those files are absent. With --export, the computed rows
    are also written to <export>/<name>.csv."""
    f = a.data / ESTIMATES / f"{name}.csv"
    if from_estimates(a):
        types = pd.read_csv(need(a.data / ESTIMATES / COLUMN_TYPES), dtype=str, keep_default_na=False)
        types = dict(zip(types[types.file == f.name].column, types[types.file == f.name].type))
        d = pd.read_csv(need(f), dtype={c: READ_AS.get(t, str) for c, t in types.items()},
                        keep_default_na=False, na_values=[""])
        for c, t in types.items():
            if t == "text":   # an empty text cell was empty text, not a missing value
                d[c] = d[c].where(d[c].notna(), "")
            elif t == "mixed":   # numbers and text in one column: each cell takes its own type back
                d[c] = pd.Series(["" if pd.isna(x) else _cell(x) for x in d[c].astype(object)], index=d.index,
                                 dtype=object)
            elif t == "missing":
                d[c] = np.nan
        return d
    d = compute(a)
    if a.export is not None:
        a.export.mkdir(parents=True, exist_ok=True)
        d.to_csv(a.export / f"{name}.csv", index=False)
        # each column's type, so that the shared copy is read back as it was written
        t_f = a.export / COLUMN_TYPES
        old = pd.read_csv(t_f, dtype=str, keep_default_na=False) if t_f.exists() else pd.DataFrame(
            columns=["file", "column", "type"])
        new = pd.DataFrame({"file": f.name, "column": [str(c) for c in d.columns],
                            "type": [_column_type(d[c]) for c in d.columns]})
        pd.concat([old[old.file != f.name], new]).to_csv(t_f, index=False)
    return d


def _cell(v):
    """A cell of a mixed column: an int or a float when it was written as one, else its text (empty: missing)."""
    if not isinstance(v, str):
        return v
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v) if v.lower() not in ("nan", "inf", "-inf") else v
    except ValueError:
        return v


COLUMN_TYPES = "column_types.csv"
READ_AS = {"int": "Int64", "float": "float64", "bool": "boolean", "text": str, "mixed": str, "missing": str}


def _column_type(s):
    """int, float, bool, text, missing (every cell empty) or mixed (text and numbers in one column)."""
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_integer_dtype(s):
        return "int"
    if pd.api.types.is_float_dtype(s):
        return "float"
    v = s.dropna()
    if v.empty:
        return "missing"
    kinds = {_type(x) for x in v}
    return "text" if kinds == {"text"} else "mixed"


def values(a, name, compute):
    """Like frame(), for a dict of named values (written as two columns, key and value)."""
    if from_estimates(a):
        d = pd.read_csv(need(a.data / ESTIMATES / f"{name}.csv"), dtype=str, keep_default_na=False)
        return {k: _typed(v, t) for k, v, t in zip(d.key, d.value, d.type)}
    vals = compute(a)
    frame(a, name, lambda _: pd.DataFrame({"key": list(vals), "value": [_text(v) for v in vals.values()],
                                           "type": [_type(v) for v in vals.values()]}))
    return vals


def _type(v):
    if isinstance(v, (bool, np.bool_)):
        return "bool"
    if isinstance(v, (int, np.integer)):
        return "int"
    if isinstance(v, (float, np.floating)):
        return "float"
    return "text"


def _text(v):
    return repr(float(v)) if _type(v) == "float" else str(v)


def _typed(v, t):
    """A value read back as it was written: the same type, and a printed cell keeps its printed digits."""
    if t == "int":
        return int(v)
    if t == "float":
        return float(v)
    if t == "bool":
        return v == "True"
    return v


def need(path):
    """An input that does not exist yet stops the script with its name, never with an empty figure."""
    if not Path(path).exists():
        raise SystemExit(f"missing input: {path}")
    return Path(path)


def journals(cfg):
    """(code, label, colour, marker) for each journal of the study, in the order of config/study.yaml."""
    out = []
    for i, j in enumerate(cfg["journals"]):
        out.append((j["code"], journal_label(j), JOURNAL_COLOURS[i % len(JOURNAL_COLOURS)],
                    JOURNAL_MARKERS[i % len(JOURNAL_MARKERS)]))
    return out


def journal_label(j):
    """The name readers use: the initials when the code is the initials of the journal's name (JCR for Journal of
    Consumer Research), and the full name otherwise (Marketing Science, not MKSC)."""
    initials = "".join(w[0] for w in j["name"].split() if w.lower() not in ("of", "the", "and", "in"))
    return j["code"].upper() if initials.upper() == j["code"].upper() else j["name"]


def halves(cfg):
    """Every half-year of the window, '2019H1' to '2026H2', in order."""
    a, z = S.as_date(cfg["window"]["start"]), S.as_date(cfg["window"]["end"])
    out = []
    for y in range(a.year, z.year + 1):
        for h in (1, 2):
            first = dt.date(y, 1 if h == 1 else 7, 1)
            last = dt.date(y, 6, 30) if h == 1 else dt.date(y, 12, 31)
            if first <= z and last >= a:
                out.append(f"{y}H{h}")
    return out


def half_of(d):
    d = S.as_date(d)
    return None if d is None else f"{d.year}H{1 if d.month <= 6 else 2}"


def half_label(h):
    y, k = h.split("H")
    return f"{y}\n{'Jan-Jun' if k == '1' else 'Jul-Dec'}"


def launch_x(cfg, hs):
    """Where ChatGPT's release falls on an axis whose half-year i spans i - 0.5 to i + 0.5."""
    d = S.as_date(cfg["chatgpt_launch"])
    h = half_of(d)
    first = dt.date(d.year, 1 if h.endswith("H1") else 7, 1)
    last = dt.date(d.year, 6, 30) if h.endswith("H1") else dt.date(d.year, 12, 31)
    frac = ((d - first).days + 0.5) / ((last - first).days + 1)
    return hs.index(h) - 0.5 + frac


def launch_line(ax, cfg, hs, text=True, y=0.97):
    x = launch_x(cfg, hs)
    ax.axvline(x, color=LAUNCH_COLOUR, lw=0.8, ls=(0, (4, 3)), zorder=0)
    if text:
        d = S.as_date(cfg["chatgpt_launch"])
        ax.text(x - 0.25, y, f"ChatGPT launch\n{d.day} {d:%b} {d.year}", transform=ax.get_xaxis_transform(), ha="right",
                va="top", color=LAUNCH_COLOUR, fontsize=6.5, linespacing=1.1)


def year_axis(ax, hs):
    """A tick at every half-year, and each year's label centred under its two half-years."""
    ax.set_xlim(-0.6, len(hs) - 0.4)
    ax.set_xticks(range(len(hs)), minor=True)
    ax.set_xticks([])
    ax.tick_params(axis="x", which="minor", length=2)
    for i, h in enumerate(hs):
        if h.endswith("H1"):
            # a fixed distance below the axis, clear of the ticks however small the panel
            ax.annotate(h[:4], xy=(i + 0.5, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, -3.2),
                        textcoords="offset points", ha="center", va="top", fontsize=6.5)


def period_axis(ax, hs, labels=True, every=1):
    ax.set_xlim(-0.6, len(hs) - 0.4)
    ticks = list(range(0, len(hs), every))
    ax.set_xticks(ticks)
    ax.set_xticklabels([half_label(hs[i]) for i in ticks] if labels else [], linespacing=1.0)
    ax.tick_params(axis="x", length=2)


def percent_axis(ax, label=ALPHA_LABEL, top=None, bottom=0):
    ax.set_ylabel(label)
    lo, hi = ax.get_ylim()
    ax.set_ylim(bottom, top if top is not None else max(hi, 0.01))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{round(v * 100, 4):g}%"))


def panel_letter(ax, letter, x=-0.07, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


def errorbar(ax, x, mid, lo, hi, colour, marker="o", label=None, line=True, ms=3.2, lw=1.0, mfc=None, zorder=3,
             ls="-", alpha=1.0):
    """A trend with its 95 percent interval. The interval is drawn as given (it is not symmetric around the point).
    A half-year without an estimate breaks the line rather than joining its neighbours."""
    x, mid, lo, hi = (np.asarray(v, dtype=float) for v in (x, mid, lo, hi))
    err = np.vstack([np.clip(mid - lo, 0, None), np.clip(hi - mid, 0, None)])
    ax.errorbar(x, mid, yerr=err, fmt="none", ecolor=colour, elinewidth=0.6, capthick=0.6, alpha=0.8 * alpha,
                zorder=zorder)
    # break the line where consecutive points are more than one half-year apart
    xr = np.round(x)
    breaks = np.where(np.diff(xr) > 1.01)[0] + 1
    xs, ys = np.insert(x, breaks, np.nan), np.insert(mid, breaks, np.nan)
    ax.plot(xs, ys, marker=marker, ms=ms, lw=lw if line else 0, ls=ls, color=colour, mfc=mfc or colour, mec=colour,
            mew=0.6, label=label, zorder=zorder + 1, alpha=alpha)


def on_axis(df, hs, period_col="period"):
    """Rows whose period is a half-year of the window, with their x position. Half-years without a row stay empty."""
    pos = {h: i for i, h in enumerate(hs)}
    d = df[df[period_col].isin(pos)].copy()
    d["x"] = d[period_col].map(pos)
    return d.sort_values("x")


def one_row_per(df, keys):
    dup = df[df.duplicated(keys, keep=False)]
    if len(dup):
        raise SystemExit(f"more than one row for {keys}: {dup[keys].head(4).to_dict('records')}")
    return df


def no_empty_vocabulary(df, value="alpha_mle", by=("section", "vocabulary")):
    """Refuses a vocabulary whose estimate is exactly 0.5 in every row of a group: the optimizer's starting value,
    which the fit returns when the vocabulary has no words (as for the parts of speech in a run made before they were
    tagged). Such a vocabulary is never drawn or printed."""
    by = [c for c in by if c in df.columns]
    if value not in df.columns or "vocabulary" not in by:
        return df
    empty = [k for k, g in df.groupby(by) if len(g) and (g[value].astype(float) == 0.5).all()]
    if empty:
        raise SystemExit(f"the estimate is exactly 0.5 in every row for {empty[:6]}: the vocabulary has no words in "
                         f"this run; rerun the estimate with its words, or leave the vocabulary out")
    return df


def estimate_rows(df):
    """The estimate's rows as the paper reports them. Each fit-year half-year is estimated with the human side fitted
    without it (left_out true); every other period has one row. Exactly one row per group is kept."""
    keys = [c for c in ("section", "family", "vocabulary", "journal", "characteristic", "group", "period")
            if c in df.columns]
    if "left_out" in df.columns:
        lo = df["left_out"].astype(str).str.lower() == "true"
        both = df[lo][keys].merge(df[~lo][keys], on=keys)
        df = pd.concat([df[lo], df[~lo].merge(both, on=keys, how="left", indicator=True)
                        .query("_merge == 'left_only'").drop(columns="_merge")])
    return one_row_per(df, keys)


def bootstrap_share(groups, n_boot, seed):
    """The share sum(num) / sum(den) of a list of articles, with the 2.5 and 97.5 percentiles of n_boot resamples of
    whole articles. groups: an array of shape (articles, 2) holding each article's numerator and denominator."""
    a = np.asarray(groups, dtype=float)
    if len(a) == 0 or a[:, 1].sum() <= 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    num, den = a[idx, 0].sum(1), a[idx, 1].sum(1)
    shares = num / np.where(den > 0, den, np.nan)
    return a[:, 0].sum() / a[:, 1].sum(), float(np.nanpercentile(shares, 2.5)), float(np.nanpercentile(shares, 97.5))


def seed_of(cfg, *names):
    base = int(cfg.get("estimate", {}).get("seed", 0))
    return (base + sum(ord(c) * (i + 1) for i, c in enumerate("/".join(names)))) % (2 ** 32)


def counts(values):
    v = [int(x) for x in values if pd.notna(x)]
    if not v:
        raise SystemExit("no group has a count of articles")
    return {"mean": int(round(sum(v) / len(v))), "min": min(v), "max": max(v)}


def text_boxes(fig):
    """Every piece of text that the figure shows, as (what, bounding box in pixels) after drawing: tick labels, axis
    labels, titles, legend entries and titles, panel letters and other text in an axes or on the figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    out = []

    def add(kind, t):
        if t is not None and t.get_visible() and t.get_text().strip() and t.get_alpha() != 0:
            out.append((f"{kind} {t.get_text().strip()!r}", t.get_window_extent(r)))
    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        for axis, name in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                # a tick outside the axis's range is listed but never drawn
                if axis.get_visible() and lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    add(f"axes {i} {name} tick", tick.label1)
                    if tick.label2.get_visible():
                        add(f"axes {i} {name} tick", tick.label2)
            add(f"axes {i} {name} label", axis.label)
        for t in (ax.title, ax._left_title, ax._right_title):
            add(f"axes {i} title", t)
        for t in ax.texts:
            add(f"axes {i} text", t)
        if ax.get_legend() is not None:
            for t in ax.get_legend().get_texts():
                add(f"axes {i} legend", t)
    for lg in fig.legends:
        for t in lg.get_texts():
            add("figure legend", t)
        add("figure legend title", lg.get_title())
    for t in fig.texts:
        add("figure text", t)
    return out


def text_overlaps(fig, pad=0.5):
    """Pairs of text boxes that overlap by more than pad pixels each way: [(what, what)]."""
    boxes = text_boxes(fig)
    bad = []
    for i in range(len(boxes)):
        a, ba = boxes[i]
        for b, bb in boxes[i + 1:]:
            w = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            h = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if w > pad and h > pad:
                bad.append((a, b))
    return bad


def save(fig, out, name):
    """Writes <out>/paper/figures/<name>.pdf and .png; refuses a figure in which any two pieces of text overlap."""
    bad = text_overlaps(fig)
    if bad:
        plt.close(fig)
        raise SystemExit(f"{name}: {len(bad)} pairs of text overlap, such as " + "; ".join(
            f"{x} and {y}" for x, y in bad[:4]))
    d = Path(out) / "paper" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(d / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return d / f"{name}.pdf", d / f"{name}.png"


def write_numbers(out, name, script, values):
    """Write this script's numbers to <out>/paper/numbers/<name>.json; a number that is not finite is refused."""
    d = Path(out) / "paper" / "numbers"
    d.mkdir(parents=True, exist_ok=True)
    rows = {}
    for k, v in sorted(values.items()):
        if isinstance(v, (float, np.floating)):
            if not math.isfinite(float(v)):
                raise SystemExit(f"{k} is not a finite number")
            v = float(v)
        elif isinstance(v, (np.integer,)):
            v = int(v)
        rows[k] = {"value": v, "script": script}
    f = d / f"{name}.json"
    f.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return f


EDITED_DEFAULT = (("section", "front"), ("family", "pooled"), ("vocabulary", "all"))


def edited_main(d, by_model=False):
    """The rows of data/edited/scores.csv for the front, every word and all models together (code/
    edited_scores.py: an empty family means all families, an empty vocabulary a measure without one). With
    by_model, one model's rows are kept too (they carry that model's family); the estimate's rows for one family
    of reference paragraphs (model 'all', family set) are left out either way."""
    for col, v in EDITED_DEFAULT:
        if col not in d.columns or (col == "family" and by_model):
            continue
        d = d[d[col].fillna(v).astype(str).replace("", v) == v]
    if by_model and "family" in d.columns and "model" in d.columns:
        fam = d.family.fillna("").astype(str).replace("pooled", "")
        d = d[(d.model.astype(str) != "all") | (fam == "")]
    return d


def cut(cfg):
    """The first day of 'after' (config cut, 2023-01-01: every article of 2022 counts as before), as
    'YYYY-MM-DD'; a date before it is before. The release date (chatgpt_launch) is only for the text and the line."""
    return str(cfg.get("cut") or cfg["chatgpt_launch"])[:10]


BAND = "#cfcac4"
FLOOR = "#9a948d"
FLOOR_PERIOD = "2022"


def floor_row(est, journal="all"):
    """The estimate's floor in rows already cut to one section, family and vocabulary: its value on the articles
    outside every fit, online in 2022 (period '2022'), or None."""
    f = est[(est.journal == journal) & (est.period == FLOOR_PERIOD)]
    return f.iloc[0] if len(f) == 1 else None


def pooled_journal(d):
    """The estimate's journal for the paper's pooled values: 'all', every checked article of the seven journals (the
    census of the seven journals). The rows of journal 'five' are kept for the
    keys estimate5_*, which the estimate step writes."""
    return "all"


def sampled_journals(cfg):
    """The journals that Pangram scored only as a sample (pangram.after_main.journals, in lower case): they appear
    under their own names, never in the pooled 'all journals' value, which is the five main journals scored in full."""
    return {str(j).lower() for j in (((cfg.get("pangram") or {}).get("after_main") or {}).get("journals") or [])}


def estimate_floors(a):
    """{section: floor row} from data/estimate/llm_modified_share.csv, all journals pooled, with the configured family
    and vocabulary; {} when the file or its floor rows do not exist yet."""
    f = path(a, "data/estimate/llm_modified_share.csv")
    if not f.exists():
        return {}
    fc = fig_cfg(a.cfg)
    d = pd.read_csv(f)
    d = d[(d.family == fc.get("family", "pooled")) & (d.vocabulary == fc.get("vocabulary", "all"))]
    d = estimate_rows(d)
    return {s: r for s in d.section.unique() if (r := floor_row(d[d.section == s])) is not None}


def floor_band(ax, row, text=False):
    """The floor drawn beside an estimate: a grey line at its value and a light band over its 95 percent interval."""
    if row is None:
        return
    ax.axhspan(float(row.lo_article), float(row.hi_article), color=FLOOR, alpha=0.16, lw=0, zorder=0)
    ax.axhline(float(row.alpha_mle), color=FLOOR, lw=0.7, ls=(0, (2, 2)), zorder=0)
    if text:
        ax.text(0.995, float(row.alpha_mle), f"False-positive rate,\n{float(row.alpha_mle) * 100:.0f}%",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.5, color="#6b655e",
                linespacing=1.05)


def marker_found(e):
    """True when a marker occurs at least once in the rows drawn."""
    v = pd.concat([e.rate, e.hi]).astype(float) if len(e) else pd.Series(dtype=float)
    return bool(len(v)) and float(v.fillna(0).max()) > 0


def marker_panel(ax, e, cfg, hs, colour, ms=2.0, lw=0.8):
    """One marker's rate by half-year (Figure 5 and Web Appendix E): its band projected from the trend before
    ChatGPT, the rate with its interval, and three year labels. The scale follows the observed rates and their
    intervals, so a band far above them is cut at the top; a marker never found says so and has no band."""
    found = marker_found(e)
    if found and {"band_lo", "band_hi"} <= set(e.columns):
        ax.fill_between(e.x, e.band_lo, e.band_hi, color=BAND, alpha=0.6, lw=0, zorder=1)
    errorbar(ax, e.x, e.rate, e.lo, e.hi, colour, "o", ms=ms, lw=lw)
    launch_line(ax, cfg, hs, text=False)
    year_axis(ax, hs)
    for t in ax.texts:  # the first year, the first after the release, the last
        if t.get_text() not in (hs[0][:4], str(int(hs[0][:4]) + 4), hs[-1][:4]):
            t.set_text("")
    if found:
        ax.set_ylim(0, float(pd.concat([e.rate, e.hi]).astype(float).max()) * 1.3)
    else:
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.text(0.78, 0.5, "None found", transform=ax.transAxes, ha="center", va="center", fontsize=6.5,
                color="#6b6b6b")
    return found


def sign_labels(tested):
    """Each marker's name for readers: the file's label when it has one, else its code in words ('em_dash' becomes
    'Em dash')."""
    if "label" in tested.columns:
        labels = {s: (str(v) if isinstance(v, str) and v.strip() else sign_label(s))
                  for s, v in zip(tested.sign, tested["label"])}
        # a label that names another marker by its code ('em dash, closed (part of em_dash)') names it in words
        import re
        codes = sorted(labels, key=len, reverse=True)
        pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, codes)) + r")(?![A-Za-z0-9_])")
        return {s: pat.sub(lambda m: labels[m.group(1)] if m.group(1) != s else m.group(1), v) if codes else v
                for s, v in labels.items()}
    return {s: sign_label(s) for s in tested.sign}


# the markers' codes start with their family (src/markers): a word, an excess word, a word list, a phrase, ...
SIGN_PREFIX = {"w", "ev", "wl", "p", "pl", "s", "c", "g", "pf", "st"}
WORD_PREFIX = {"w", "ev"}


def sign_label(code):
    """'w_delve' becomes '"delve"', 'p_worth_noting' becomes 'Worth noting', 'em_dash' becomes 'Em dash'."""
    head, _, rest = str(code).partition("_")
    if head in SIGN_PREFIX and rest:
        if head in WORD_PREFIX:
            return f'"{rest.replace("_", " ")}"'
        code = rest
    s = str(code).replace("_", " ")
    return s[:1].upper() + s[1:]


def fig_cfg(cfg):
    return cfg.get("figures", {})
