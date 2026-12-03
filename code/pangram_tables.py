"""Pangram 4.1 beyond the shares of Figure 2, as Web Appendix tables.

Called by code/web_appendix_tables.py, which writes the tables; every function returns (title, table, note) and
puts the numbers that the manuscript uses into a.nums.

    WA-C3  the expected share from class_probabilities beside the labelled shares, by half-year
    WA-C4  texts above 20 and 50 percent AI-generated (Caldara and Fernandez-Villaverde) and in Gartenberg and
           colleagues' bands of the word-weighted AI-assistance score, by year
    WA-C5  windows flagged as humanized, by half-year
    WA-C6  where the AI windows fall inside a text: its opening, middle and closing third, from the offsets
    WA-I5  the main series on High-confidence windows only
    WA-G2  Pangram's shares corrected for its false alarms and its detection (Rogan and Gladen), by kind of use

Inputs: data/pangram/items.jsonl and windows.jsonl. Articles: set 'articles', the configured version, the newest line
for each text, only scored articles (src/common/scored.py), and only the windows of the text whose result is used
(matched on key and sha256). Edited paragraphs: set 'edited', by task, all editing models pooled.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import figstyle as F  # noqa: E402
from common import scored  # noqa: E402

KIND = {"AI-Generated": "generated", "AI-Assisted": "assisted", "Human Written": "human"}
ITEMS = ("front", "general_discussion")   # the analysed parts of an article; any other item is not read
PARTS = {"front": "Abstract, introduction and background", "general_discussion": "General discussion", "all": "All parts"}
TASKS = {"original": "Original paragraphs", "proofread": "Proofreading", "edit": "Language editing",
         "rewrite": "Rewriting in the model's own words", "liang": "Writing from an outline"}
MEASURES = {"generated": "Words AI-generated", "any": "Words AI-generated or AI-assisted"}


class Skip(Exception):
    pass


def pct(v, digits=1):
    return "" if v is None or pd.isna(v) else f"{v * 100:.{digits}f}"


def ci(mid, lo, hi, digits=1):
    if pd.isna(mid):
        return ""
    return pct(mid, digits) if pd.isna(lo) or pd.isna(hi) else \
        f"{pct(mid, digits)} [{pct(lo, digits)}, {pct(hi, digits)}]"


def _lines(path):
    with open(path, encoding="utf-8") as f:
        for x in f:
            if x.strip():
                yield json.loads(x)


def class_order(cfg):
    return list(F.fig_cfg(cfg).get("pangram_class_order", ["human", "assisted", "generated"]))


def windows(a, which="articles"):
    """One row per window of the texts in the set: 'articles' (scored articles) or 'edited' (the edited set).
    Cached on a, because every table reads the same windows."""
    cache = a.__dict__.setdefault("_pangram_windows", {})
    if which in cache:
        return cache[which]
    items_f, windows_f = a.data / "data/pangram/items.jsonl", a.data / "data/pangram/windows.jsonl"
    if not items_f.exists() or not windows_f.exists():
        raise Skip("data/pangram/items.jsonl or windows.jsonl does not exist yet")
    version = str(a.cfg.get("pangram", {}).get("version") or "4.1")
    items = {}
    for r in _lines(items_f):
        if (str(r.get("version")) == version and r.get("set", "articles") == which
                and (which != "articles" or r.get("item") in ITEMS)):
            items[r["key"]] = r
    meta = {}
    if which == "articles":
        keep = scored.articles(a.cfg, a.data / "data/census/census.csv")
        launch = F.cut(a.cfg)   # the cut: every article of 2022 is before
        # the seven journals: each window row has its article's expansion weight w (pangram_prevalence.weigh), so that
        # a pooled share over windows is the census's share
        for k, r in items.items():
            art = keep.get(str(r["paper"]).lower())
            if art:
                d = str(art["date_online"])[:10]
                meta[(k, r.get("sha256"))] = dict(paper=str(r["paper"]).lower(), item=r.get("item"),
                                                  journal=art["journal"].upper(), half=F.half_of(d), year=d[:4],
                                                  before=d < launch)
    else:
        for k, r in items.items():
            meta[(k, r.get("sha256"))] = dict(paper=k, item=r.get("section"), task=r.get("task"),
                                              model=r.get("model"))
    seen = {}
    for w in _lines(windows_f):
        m = meta.get((w["key"], w.get("sha256")))
        if m is not None:
            seen[(w["key"], w.get("sha256"), w.get("window"))] = (m, w)
    if not seen:
        raise Skip(f"no Pangram passage of the set '{which}' yet")
    order = class_order(a.cfg)
    rows = []
    for (key, _sha, _i), (m, w) in seen.items():
        p = w.get("class_probabilities")
        probs = dict(zip(order, p)) if isinstance(p, (list, tuple)) and len(p) == len(order) else {}
        rows.append(dict(m, key=key, kind=KIND.get(w.get("label"), "human"),
                         words=float(w.get("word_count") or 0), score=w.get("ai_assistance_score"),
                         confidence=w.get("confidence"), humanized=w.get("is_humanized"),
                         p_human=probs.get("human"), p_assisted=probs.get("assisted"),
                         p_generated=probs.get("generated"),
                         start=w.get("start_index"), end=w.get("end_index")))
    d = pd.DataFrame(rows)
    for c in ("score", "p_human", "p_assisted", "p_generated", "start", "end"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["text_end"] = d.groupby("key").end.transform("max")
    if which == "articles":
        import pangram_prevalence as P
        papers = d.drop_duplicates("paper")
        n_h = papers.groupby([papers.journal.str.lower(), papers.half]).size()
        pop = P.half_population(a.cfg, a.data / "data/census/census.csv")
        w = {(j, h): max(pop.get((j, h), n), n) / n for (j, h), n in n_h.items()}
        d["w"] = [w[(j, h)] for j, h in zip(d.journal.str.lower(), d.half)]
    else:
        d["w"] = 1.0
    cache[which] = d
    return d


def check_class_order(d, cfg):
    """The configured order of class_probabilities is used only when the most probable class is the window's label
    in at least 90 percent of the windows that report the probabilities."""
    p = d.dropna(subset=["p_human", "p_assisted", "p_generated"])
    if p.empty:
        raise Skip("no passage reports class_probabilities")
    top = p[["p_human", "p_assisted", "p_generated"]].to_numpy().argmax(axis=1)
    agree = float((np.array(["human", "assisted", "generated"])[top] == p.kind.to_numpy()).mean())
    if agree < 0.9:
        raise Skip(f"class_probabilities read in the order {class_order(cfg)} match the labels in only "
                   f"{agree:.0%} of passages; set figures.pangram_class_order")
    return p


def per_article(d, cols):
    """Sums of the given columns over each article's windows, with its words."""
    return d.groupby("paper")[cols + ["words"]].sum()


def share(g, col, a, *seed):
    """The ratio of sums of col to words over articles, with its article-bootstrap interval."""
    if g.empty:
        return np.nan, np.nan, np.nan
    s = per_article(g, [col])
    return F.bootstrap_share(s[[col, "words"]].to_numpy(), int(a.cfg["estimate"]["bootstrap"]),
                             F.seed_of(a.cfg, "pangram_tables", col, *seed))


def with_words(d):
    return d.assign(w_generated=d.words * (d.kind == "generated"), w_assisted=d.words * (d.kind == "assisted"),
                    w_any=d.words * (d.kind != "human"))


def periods(d):
    """Every half-year, then the articles online before and after ChatGPT's release."""
    out = [(h, d[d.half == h]) for h in sorted(d.half.unique())]
    return out + [("Online 2019 to 2022", d[d.before]), ("Online from 2023", d[~d.before])]


# ---------------------------------------------------------------------------------------------------------------------

def wa_c3(a):
    d = with_words(check_class_order(windows(a), a.cfg))
    d = d.assign(e_generated=d.words * d.p_generated, e_assisted=d.words * d.p_assisted)
    rows = []
    for label, g in periods(d):
        r = {"Period": label, "Articles": g.paper.nunique()}
        for k, name in (("generated", "AI-generated"), ("assisted", "AI-assisted")):
            lab = share(g, f"w_{k}", a, label, "labelled")
            exp = share(g, f"e_{k}", a, label, "expected")
            r[f"{name}: labelled"] = ci(*lab)
            r[f"{name}: expected"] = ci(*exp)
            if label == "Online from 2023":
                a.nums[f"pangram_labelled_{k}_after_pct"] = round(lab[0] * 100, 2)
                a.nums[f"pangram_expected_{k}_after_pct"] = round(exp[0] * 100, 2)
        # the abstract, introduction and conceptual background alone, as the Results test each half-year (the same
        # bootstrap as code/results_numbers.py, so the intervals are the ones the Results read)
        front = g[g.item == "front"]
        r["AI-generated: labelled, abstract to conceptual background"] = ci(
            *share(front, "w_generated", a, "results", label), digits=2)
        rows.append(r)
    return ("PANGRAM 4.1: SHARE OF WORDS BY LABEL AND BY CLASS PROBABILITY, BY HALF-YEAR", pd.DataFrame(rows),
            "Labelled: the share of words in passages that Pangram labels AI-generated or AI-assisted. Expected: the "
            "share of words weighted by each passage's probability of that class, with no threshold. Percent [95 "
            "percent interval over articles]; the abstract, introduction and conceptual background and the general "
            "discussion together, except the last column, which gives the abstract, introduction and conceptual "
            "background alone.")


def texts(d):
    """One row per text: its share of words AI-generated and its word-weighted AI-assistance score."""
    d = d.assign(w_generated=d.words * (d.kind == "generated"), w_score=d.words * d.score.fillna(0))
    t = d.groupby("key").agg(words=("words", "sum"), gen=("w_generated", "sum"), ws=("w_score", "sum"),
                             year=("year", "first"), before=("before", "first"), item=("item", "first"))
    t = t[t.words > 0]
    return t.assign(fraction=t.gen / t.words, score=t.ws / t.words)


def wa_c4(a):
    fc = F.fig_cfg(a.cfg)
    cuts = fc.get("caldara_cuts", [0.2, 0.5])
    bands = fc.get("gartenberg_bands", [0.15, 0.30, 0.70])
    # the census's shares, weighted by journal and half-year as in results/pangram/prevalence.csv (the same values as
    # the text and Table WA-I7), not the plain share of the scored texts
    f = a.data / "results/pangram/prevalence.csv"
    if not f.exists():
        raise Skip("results/pangram/prevalence.csv does not exist yet")
    prev = pd.read_csv(f)
    prev = prev[prev.journal == "all"]
    names = ([f"Score under {bands[0]:.0%}"]
             + [f"Score {lo:.0%} to {hi:.0%}" for lo, hi in zip(bands[:-1], bands[1:])]
             + [f"Score {bands[-1]:.0%} or more"])
    band_keys = ["band_" + "_".join(str(round(100 * x)) for x in pair)
                 for pair in zip([0] + list(bands), list(bands) + [1])]
    order = ["before"] + sorted(p for p in prev.period.astype(str).unique() if p not in ("before", "after")) + ["after"]
    labels = {"before": "Online 2019 to 2022", "after": "Online from 2023"}
    rows = []
    for p in order:
        g = prev[prev.period.astype(str) == p].set_index("measure")
        if g.empty:
            continue
        cell = lambda m: ci(*g.loc[m, ["value", "lo", "hi"]]) if m in g.index else ""  # noqa: E731
        r = {"Period": labels.get(p, p), "Texts": int(g.n_texts.max()) if "n_texts" in g else ""}
        for c in cuts:
            m = f"texts_over_{round(c * 100)}"
            r[f"Over {c:.0%} AI-generated"] = cell(m)
            if p == "after" and m in g.index:
                a.nums[f"pangram_texts_over_{round(c * 100)}_after_pct"] = round(g.loc[m, "value"] * 100, 2)
        for n_, m in zip(names, band_keys):
            r[n_] = cell(m)
        rows.append(r)
    if not rows:
        raise Skip("results/pangram/prevalence.csv has no row for the seven journals")
    return ("PANGRAM 4.1: TEXTS ABOVE TWO SHARES OF AI-GENERATED WORDS AND IN FOUR BANDS OF THE AI-ASSISTANCE SCORE",
            pd.DataFrame(rows),
            "Percent of texts [95 percent interval], the census's share estimated from the texts that Pangram "
            "scored, each journal and half-year weighted by its number of articles, as in Table WA-C7. "
            "A text is the abstract, introduction and conceptual background as one text, or the general discussion "
            "as another. The cut-offs of "
            "20 and 50 percent of words AI-generated are those of Caldara and Fernández-Villaverde (2026); the bands of "
            "the AI-assistance score, averaged over a text's passages by their words, are those of Gartenberg et "
            "al. (2026).")


def wa_c5(a):
    d = windows(a)
    if d.humanized.isna().all():
        raise Skip("no passage reports is_humanized")
    d = d.assign(h=d.humanized.fillna(False).astype(bool))
    rows = []
    for label, g in periods(d):
        r = {"Period": label, "Passages": len(g), "Passages flagged as humanized": pct(g.h.mean(), 2),
             "Words in such passages": pct((g.words * g.h).sum() / g.words.sum(), 2) if g.words.sum() else ""}
        rows.append(r)
        if label in ("Online 2019 to 2022", "Online from 2023"):
            key = "before" if label == "Online 2019 to 2022" else "after"
            a.nums[f"pangram_humanized_windows_{key}_pct"] = round(g.h.mean() * 100, 3)
    return ("PANGRAM 4.1: PASSAGES FLAGGED AS HUMANIZED, BY HALF-YEAR", pd.DataFrame(rows),
            "Percent of passages, and of words, that Pangram flags as text passed through a humanizer.")


THIRDS = ["Opening third", "Middle third", "Closing third"]


def wa_c6(a):
    d = windows(a)
    d = d.dropna(subset=["start", "end", "text_end"])
    d = d[d.text_end > 0]
    if d.empty:
        raise Skip("no passage reports its offsets")
    mid = (d.start + d.end) / 2 / d.text_end
    d = d.assign(third=pd.cut(mid, [-np.inf, 1 / 3, 2 / 3, np.inf], labels=THIRDS))
    rows = []
    for when, g0 in (("Online 2019 to 2022", d[d.before]), ("Online from 2023", d[~d.before])):
        for item in ("front", "general_discussion", "all"):
            g1 = g0 if item == "all" else g0[g0.item == item]
            for k, name in (("generated", "AI-generated"), ("assisted", "AI-assisted")):
                r = {"Articles": when, "Part": PARTS[item], "Words": name, "Texts": g1.key.nunique()}
                for t in THIRDS:
                    g = g1[g1.third == t]
                    v = (g.words * (g.kind == k)).sum() / g.words.sum() if g.words.sum() else np.nan
                    r[t] = pct(v)
                    if when == "Online from 2023" and item == "all" and k == "generated":
                        a.nums[f"pangram_generated_after_{t.split()[0].lower()}_pct"] = round(v * 100, 2)
                rows.append(r)
    return ("PANGRAM 4.1: SHARE OF WORDS AI-GENERATED AND AI-ASSISTED IN THE OPENING, MIDDLE AND CLOSING THIRD OF "
            "EACH TEXT", pd.DataFrame(rows),
            "Percent of the words in each third of a text that fall in passages with the label. A passage belongs to "
            "the third that contains its midpoint, from its offsets in the text.")


def wa_j5(a):
    d = with_words(windows(a))
    high = d[d.confidence.astype(str).str.lower() == "high"]
    rows = []
    for label, g in periods(d):
        gh = high[high.half == label] if label.startswith(("1", "2")) else \
            high[high.before == (label == "Online 2019 to 2022")]
        r = {"Period": label, "Articles": g.paper.nunique()}
        for k, name in (("generated", "AI-generated"), ("assisted", "AI-assisted")):
            al = share(g, f"w_{k}", a, label, "all")
            hi = share(gh, f"w_{k}", a, label, "high")
            r[f"{name}: all passages"] = ci(*al)
            r[f"{name}: High confidence only"] = ci(*hi)
            if label == "Online from 2023":
                a.nums[f"pangram_{k}_after_high_confidence_pct"] = round(hi[0] * 100, 2)
        r["Words in High-confidence passages"] = pct(gh.words.sum() / g.words.sum()) if g.words.sum() else ""
        rows.append(r)
    return ("PANGRAM 4.1 ON ALL PASSAGES AND ON HIGH-CONFIDENCE PASSAGES ONLY, BY HALF-YEAR", pd.DataFrame(rows),
            "Share of words in passages with the label, in percent [95 percent interval over articles]; the second "
            "column of each pair counts only the passages that Pangram scores with High confidence.")


# ---------------------------------------------------------------------------------------------------------------------
# PLAN 4: the correction for false alarms and detection

def _sums(d, col, by, weighted=False):
    """Per group (an article or a paragraph), the words with the label and all words; weighted, each window counts
    with its weight to the census (column w), as in code/results_numbers.py."""
    if weighted:
        d = d.assign(**{col: d[col] * d["w"], "words": d["words"] * d["w"]})
    s = d.groupby(by)[[col, "words"]].sum()
    return s[col].to_numpy(float), s["words"].to_numpy(float)


def rogan_gladen(obs, fa, det):
    """(observed - false-alarm rate) / (detection - false-alarm rate); not defined when detection is no higher than
    the false-alarm rate. A share is kept between 0 and 1, the usual truncation of the estimator."""
    den = det - fa
    return np.clip(np.where(den > 0, (obs - fa) / np.where(den > 0, den, 1), np.nan), 0, 1)


def latest_label(cfg, h):
    """The latest half-year as the Results name it (t2_latest_label, 'July 1 to December 1, 2026')."""
    import results_numbers as T2
    got, label, _ = T2.latest(cfg)
    if got != h:
        raise SystemExit(f"latest_label: {h} is not the latest half-year {got}")
    return label


def wa_f3(a):
    art = with_words(windows(a))
    ed = with_words(windows(a, "edited"))
    tasks = [t for t in TASKS if t != "original" and t in set(ed.task)]
    if not tasks:
        raise Skip("the edited set has no edited paragraph scored by Pangram yet")
    n_boot = int(a.cfg["estimate"]["bootstrap"])
    base = art[art.before]
    if base.empty or base.paper.nunique() < 2:
        raise Skip("no Pangram result for articles online before ChatGPT's release")
    after = art[~art.before]
    periods_ = [("Online from 2023", after)] + [(y, after[after.year == y])
                                                      for y in sorted(after.year.unique())]
    # the latest half-year, whose corrected share the Results give (Table 2's column of that half-year)
    h = F.halves(a.cfg)[-1]
    periods_.append((latest_label(a.cfg, h), after[after.half == h]))
    import results_numbers as T2

    class _Keys(dict):   # results_numbers.paired records a few counts of its own; they are not needed here
        def pct(self, *args):
            pass
    paired_ed = T2.paired(ed, _Keys())
    rows = []
    for m in MEASURES:
        col = f"w_{m}"
        rng = np.random.default_rng(F.seed_of(a.cfg, "rogan_gladen", m))
        fa_n, fa_d = _sums(base, col, "paper")
        fa_i = rng.integers(0, len(fa_n), (n_boot, len(fa_n)))
        fa = fa_n.sum() / fa_d.sum()
        fa_b = fa_n[fa_i].sum(1) / fa_d[fa_i].sum(1)
        for t in tasks:
            de_n, de_d = _sums(ed[ed.task == t], col, "key")
            de_i = rng.integers(0, len(de_n), (n_boot, len(de_n)))
            det = de_n.sum() / de_d.sum()
            det_b = de_n[de_i].sum(1) / de_d[de_i].sum(1)
            for label, g in periods_:
                if g.empty:
                    continue
                if label == periods_[-1][0]:
                    # the latest half-year as Table 2 computes it: each window weighted to the census (column w),
                    # the false alarms too; its own random numbers, so that the other rows' intervals stay as they were
                    rng_half = np.random.default_rng(F.seed_of(a.cfg, "rogan_gladen_half", m + t))
                    ob_n, ob_d = _sums(g, col, "paper", weighted=True)
                    ob_i = rng_half.integers(0, len(ob_n), (n_boot, len(ob_n)))
                    wf_n, wf_d = _sums(base, col, "paper", weighted=True)
                    wf_i = rng_half.integers(0, len(wf_n), (n_boot, len(wf_n)))
                    f0, f0_b = wf_n.sum() / wf_d.sum(), wf_n[wf_i].sum(1) / wf_d[wf_i].sum(1)
                    # detection from Table 2's paragraphs: those scored as published and in every kind of editing
                    pe = paired_ed[paired_ed.task == t]
                    pd_n, pd_d = _sums(pe, col, "key")
                    pd_i = rng_half.integers(0, len(pd_n), (n_boot, len(pd_n)))
                    d0, d0_b = pd_n.sum() / pd_d.sum(), pd_n[pd_i].sum(1) / pd_d[pd_i].sum(1)
                else:
                    ob_n, ob_d = _sums(g, col, "paper")
                    ob_i = rng.integers(0, len(ob_n), (n_boot, len(ob_n)))
                    f0, f0_b = fa, fa_b
                    d0, d0_b = det, det_b
                obs = ob_n.sum() / ob_d.sum()
                obs_b = ob_n[ob_i].sum(1) / ob_d[ob_i].sum(1)
                mid = float(rogan_gladen(obs, f0, d0))
                boot = rogan_gladen(obs_b, f0_b, d0_b)
                ok = np.isfinite(boot)
                lo, hi = (np.percentile(boot[ok], [2.5, 97.5]) if ok.mean() >= 0.95 else (np.nan, np.nan))
                rows.append({"Measure": MEASURES[m], "Kind of use": TASKS[t], "Period": label,
                             "Observed": pct(obs, 2), "False alarms": pct(f0, 2), "Detection": pct(d0, 1),
                             "Edited paragraphs": len(de_n), "Corrected share": ci(mid, lo, hi)})
                if label == "Online from 2023" and np.isfinite(mid):
                    a.nums[f"pangram_corrected_{m}_{t}_after_pct"] = round(mid * 100, 2)
                    if np.isfinite(lo):
                        a.nums[f"pangram_corrected_{m}_{t}_after_lo_pct"] = round(float(lo) * 100, 2)
                        a.nums[f"pangram_corrected_{m}_{t}_after_hi_pct"] = round(float(hi) * 100, 2)
    return ("PANGRAM 4.1 SHARES CORRECTED FOR FALSE ALARMS AND DETECTION, BY KIND OF USE", pd.DataFrame(rows),
            "Corrected share = (observed - false alarms) / (detection - false alarms), after Rogan and Gladen, in "
            "percent [95 percent interval from resampling the articles and the edited paragraphs]. Observed: the "
            "share of words with the label in the articles online from 2023 that Pangram scored, all their words "
            "pooled and not weighted to the census (Tables WA-C4 and WA-C7 weight each journal and year). False "
            "alarms: the same share in the scored articles online from 2019 to 2022. Detection: the same share in "
            "every paragraph of those earlier articles that Pangram scored after a model edited it in that way, all "
            "three model families together (the text gives the paragraphs scored in every version). The correction "
            "assumes that "
            "every author used that one kind of editing. A corrected share below 0 or above 100 is set to that bound; "
            "it is left empty where detection is no higher than the false alarms, and its interval where that "
            "happens in more than 5 percent of resamples. In the rows of the latest half-year, as in the Results, we "
            "weighted each journal and half-year to the census in the observed share and the false alarms, and we "
            "computed the detection on the edited paragraphs that Pangram scored both as published and after every "
            "kind of editing.")
