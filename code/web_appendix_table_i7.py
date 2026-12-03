"""Table WA-I7: each published study's headline figure in its own measure, beside ours computed the same way.

    python -X utf8 code/web_appendix_table_i7.py [--data D] [--out O]

Their numbers come from paper/numbers/literature_numbers.json (code/literature_numbers.py, each value read in its
source); a number whose key is not there yet leaves its part of the cell empty. Ours are the five main journals (JAMS
and IJRM, a sample, are left out, as in pangram_prevalence.py's 'all'), by year of first online publication:
- results/pangram/prevalence.csv (journal 'all') for the measures that file holds, so that the values equal Table 2's;
- data/pangram/items.jsonl and windows.jsonl, through pangram_prevalence.article_table, for three measures it does not
  hold: the share of words in AI-generated or AI-assisted windows (one bootstrap of the sum), the share of texts whose
  word-weighted AI assistance score is at least 0.5, and the share of texts that Pangram labels AI or Mixed;
- data/estimate/llm_modified_share.csv for the distributional estimate on abstracts, the unit of Liang et al..
The excess-word measures of Kobak et al. and of Botes et al. are not computed yet; their cells say so.
The rows on Pangram's errors (error_spec) count texts, one score each, in the before column only: the articles' texts
online before ChatGPT's release that Pangram calls AI (false positives, by each study's own rule), and the edited
set's paragraphs that a model wrote from an outline, or rewrote, that Pangram does not call AI (false negatives);
keys t3_<row>_before (percent), t3_<row>_k and t3_<row>_n.

Writes paper/tables/wa_I7.md and wa_I7.csv, and paper/numbers/web_appendix_table_i7.json (t3_<row>_<column>, in percent, with _lo
and _hi; t3_n_<column>, the articles behind our Pangram values).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
import pangram_prevalence as P  # noqa: E402

SCRIPT = "code/web_appendix_table_i7.py"
YEARS = ["2024", "2025", "2026"]
COLS = ["before"] + YEARS + ["after"]
COL_NAMES = {"before": "Ours, 2019 to 2022", "2024": "Ours, 2024", "2025": "Ours, 2025",
             "2026": "Ours, 2026",
             "after": "Ours, from 2023 (pooled)"}
EST_PERIOD = {"before": "2022", "2024": "2024", "2025": "2025", "2026": "2026", "after": "after"}
NOT_YET = "Not computed yet"


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def cell(v, digits=1):
    if v is None or pd.isna(v[0]):
        return ""
    mid, lo, hi = v
    if pd.isna(lo) or pd.isna(hi):
        return pct(mid, digits)
    return f"{pct(mid, digits)} [{pct(lo, digits)}, {pct(hi, digits)}]"


# ---- their numbers

def literature(a):
    f = a.data / "paper/numbers/literature_numbers.json"
    if not f.exists():
        return {}
    return {k: v["value"] for k, v in json.loads(f.read_text(encoding="utf-8")).items()}


def num(x):
    return f"{x:g}" if isinstance(x, (int, float)) else str(x)


def theirs(lit, parts):
    """parts: (text, key, ...) pairs; a part is shown only when all its keys exist. A part's text may hold {0}, {1}."""
    out = []
    for text, *keys in parts:
        if all(k in lit for k in keys):
            out.append(text.format(*(num(lit[k]) for k in keys)))
    return "; ".join(out)


def gartenberg_share(lit, band):
    """The share of submissions after ChatGPT in a band: the key the literature script computes, else the counts."""
    if f"lit_gartenberg_band_{band}_pct" in lit:
        return f"{float(lit[f'lit_gartenberg_band_{band}_pct']):.1f} (submissions after ChatGPT)"
    keys = [f"lit_gartenberg_band_{b}" for b in ("0_15", "15_30", "30_70", "70_100")]
    if not all(k in lit for k in keys):
        return ""
    return f"{100 * lit[f'lit_gartenberg_band_{band}'] / sum(lit[k] for k in keys):.1f} (submissions after ChatGPT)"


def gp_published(lit):
    k, n = "lit_gp_published_flagged_2025", "lit_gp_published_per_year"
    if k not in lit or n not in lit:
        return ""
    return (f"{100 * lit[k] / lit[n]:.1f} ({num(lit[k])} of {num(lit[n])} published papers in top economics and "
            f"finance journals, 2025)")


# ---- ours

def prevalence(a):
    f = a.data / "results/pangram/prevalence.csv"
    if not f.exists():
        return pd.DataFrame(columns=["journal", "period", "measure", "n_articles", "value", "lo", "hi"])
    d = P.require_census(pd.read_csv(f, dtype={"period": str}))
    return d[d.journal == "all"]


def exact_or_interval(v, lo, hi, incomplete):
    """A Pangram share of the seven journals: its interval only while some stratum is incomplete; a share with every stratum scored is exact."""
    return (v, lo, hi) if incomplete else (v, np.nan, np.nan)


def from_prevalence(prev, measure):
    def get(col):
        g = prev[(prev.measure == measure) & (prev.period == col)]
        if not len(g):
            return None
        inc = int(g.incomplete_strata.iloc[0]) if "incomplete_strata" in g.columns else 0
        return exact_or_interval(float(g.value.iloc[0]), float(g.lo.iloc[0]), float(g.hi.iloc[0]), inc)
    return get


def labels(a):
    """For each scored text (its key), the label that Pangram gave it: the newest line of the configured version."""
    version = str(a.cfg.get("pangram", {}).get("version") or "4.1")
    out = {}
    f = a.data / "data/pangram/items.jsonl"
    if not f.exists():
        return out
    for r in P.jsonl(f):
        if (r.get("set", "articles") == "articles" and str(r.get("version")) == version
                and r.get("item") in P.ITEMS):
            out[(r["paper"].lower(), r["item"])] = r.get("prediction_short")
    return out


def articles(a):
    """The seven journals' scored articles, each with its period ('before' or its year) and its texts' labels."""
    f = a.data / "data/pangram/items.jsonl"
    if not f.exists():
        return []
    arts = P.article_table(a.data, a.cfg, a.data / "data/census/census.csv")
    lab = defaultdict(list)
    for (p, _item), v in labels(a).items():
        lab[p].append(v)
    return [dict(x, labels=lab[paper]) for paper, x in arts.items()]


def extra_parts(x):
    """The extra measures of one article as (y, x), for pangram_prevalence.stratified."""
    t, labs = x["texts"], x["labels"]
    return dict(words_ai=(float(x["gen"] + x["ast"]), float(x["words"])),
                texts_score_50=(float(sum(s["score"] >= 0.5 for s in t)), float(len(t))),
                texts_flagged=(float(sum(v in ("AI", "Mixed") for v in labs)), float(len(labs))))


def extra(group):
    return P.measures(group, extra_parts)


def extra_by_period(a, arts):
    """Each extra measure for each column: the census's share of the seven journals, estimated from the scored
    articles (pangram_prevalence.stratified), with its interval only while some stratum is incomplete."""
    census = a.data / "data/census/census.csv"
    pop = P.population(a.cfg, census)
    out, n = {}, {}
    for col in COLS:
        group = [x for x in arts if (x["period"] != "before" if col == "after" else x["period"] == col)]
        if not group:
            continue
        n[col] = len(group)
        strata = P.strata_of(pop, None, {x["period"] for x in group} | ({col} if col != "after" else set()))
        incomplete = P.coverage(group, strata)[2]
        for k, v in P.stratified(group, strata, extra_parts).items():
            out[(k, col)] = exact_or_interval(*v, incomplete)
    return out, n


def estimate(a):
    f = F.path(a, "data/estimate/llm_modified_share.csv")
    if not f.exists():
        return lambda col: None, None
    d = pd.read_csv(f, dtype={"period": str})
    d = d[(d.section == "abstract") & (d.family == "pooled") & (d.vocabulary == "all")]
    d = d[d.journal == F.pooled_journal(d)]   # the five main journals, like every other value of the table

    def get(col):
        g = d[d.period == EST_PERIOD.get(col, col)]
        return (float(g.alpha_mle.iloc[0]), float(g.lo_article.iloc[0]), float(g.hi_article.iloc[0])) if len(g) else None
    return get, get("2022")


# ---- Pangram's errors, one score per text

ERROR_TESTS = {
    # name: (which texts, the test that counts a text) on (label, fraction_ai)
    "fp_ai": ("before", lambda lab, f: lab == "AI"),
    "fp_flag": ("before", lambda lab, f: lab in ("AI", "Mixed")),
    "fp_50": ("before", lambda lab, f: f >= 0.5),
    "fp_90": ("before", lambda lab, f: f >= 0.9),
    "fp_20": ("before", lambda lab, f: f > 0.2),
    "fn_outline": ("liang", lambda lab, f: lab != "AI"),
    "fn_outline_50": ("liang", lambda lab, f: f < 0.5),
    "fn_rewrite": ("rewrite", lambda lab, f: lab != "AI"),
    "fn_rewrite_50": ("rewrite", lambda lab, f: f < 0.5),
    "fn_outline_human": ("liang", lambda lab, f: lab == "Human"),
    "fn_rewrite_human": ("rewrite", lambda lab, f: lab == "Human"),
}


def checked_texts(a):
    """{(key, sha256)} of the article parts that pass the check against the PDF today (data/pangram/checked_texts.csv,
    written by code/checked_texts.py on the computer with the checked records), or None without that file."""
    f = a.data / "data/pangram/checked_texts.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, dtype=str)
    return set(zip(d.key, d.sha256))


def scored_texts(a, before_papers):
    """The texts behind the error rates, each once (the newest line of the configured version): {'before': the
    articles' texts online before ChatGPT's release, 'liang': the paragraphs that a model wrote from an outline,
    'rewrite': the paragraphs that a model rewrote}, each a list of (label, fraction_ai)."""
    version = str(a.cfg.get("pangram", {}).get("version") or "4.1")
    f = a.data / "data/pangram/items.jsonl"
    if not f.exists():
        return {}
    newest = {}
    for r in P.jsonl(f):
        if str(r.get("version")) != version:
            continue
        s = r.get("set", "articles")
        if s == "articles" and r.get("item") in P.ITEMS and r["paper"].lower() in before_papers:
            newest[("before", r["key"])] = r
        elif s == "edited" and r.get("task") in ("liang", "rewrite"):
            newest[(r["task"], r["key"])] = r
    # every scored human text, as in results/pangram/prevalence.csv: each passed the check against its PDF when it
    # was sent, also the texts whose cut was redone after they were scored
    out = defaultdict(list)
    for (group, _k), r in newest.items():
        out[group].append((r.get("prediction_short"), float(r.get("fraction_ai") or 0.0)))
    return dict(out)


def error_rates(texts):
    """{test: (texts counted, texts)} for each test of ERROR_TESTS whose texts exist."""
    out = {}
    for name, (group, test) in ERROR_TESTS.items():
        t = texts.get(group, [])
        if t:
            out[name] = (sum(bool(test(lab, f)) for lab, f in t), len(t))
    return out


def count_cell(kn, digits):
    k, n = kn
    return f"{100 * k / n:.{digits}f} ({k:,} of {n:,})"


def their_error(lit, text, *ks):
    """A published value as printed: counts with thousands separators, rates as the source gives them."""
    def show(x):
        return f"{x:,}" if isinstance(x, int) else num(x)
    return text.format(*(show(lit[k]) for k in ks)) if all(k in lit for k in ks) else ""


def error_spec(lit):
    """The rows on Pangram's errors: (row, study, texts and detector, measure, their number, our test, decimals)."""
    fp = "Human texts that Pangram calls AI"
    fn = "Texts that a model wrote that Pangram does not call AI (found: AI only, as in the study)"
    fn_mixed = "Texts that a model wrote that Pangram calls Human (found: AI or Mixed)"
    rw_mixed = "Rewrites that Pangram calls Human (found: AI or Mixed)"
    missed = lambda k: f"{100 - lit[k]:.1f}" if k in lit else None   # noqa: E731
    return [
        ("ji_fp", "Jabarian and Imas (2025)", "1,992 human passages written before 2020, in six genres; Pangram API "
         "of May 2025, one score per passage", "Human texts with a score of 0.5 or more",
         their_error(lit, "{0} at thresholds of {1} or more ({2} passages)", "lit_jabarian_fpr_pct",
                     "lit_jabarian_threshold", "lit_jabarian_human_n"), "fp_50", 2),
        ("ji_fn", "Jabarian and Imas (2025)", "Passages that four models wrote, matched to the human passages",
         "Texts that a model wrote with a score below 0.5",
         their_error(lit, "{0} to {1}, by model, at 0.5", "lit_jabarian_fnr_05_low_pct",
                     "lit_jabarian_fnr_05_high_pct"),
         "fn_outline_50", 1),
        ("evanko_fp", "Evanko and Di Natale (2025)", "Cancer research abstracts of 2021 to the third quarter of 2022; "
         "a score of 0.9 or more", "Human texts with a score of 0.9 or more",
         their_error(lit, "{0} ({1} of {2} abstracts)", "lit_evanko_fpr_pct", "lit_evanko_fp", "lit_evanko_fp_n"),
         "fp_90", 2),
        ("nakajima_fp", "Nakajima and Mizuno (2026)", "PNAS abstracts; Pangram 3.3.2", fp,
         their_error(lit, "{0} ({1} of {2} abstracts)", "lit_nakajima_fpr_pct", "lit_nakajima_fp", "lit_nakajima_fp_n"),
         "fp_ai", 2),
        ("nakajima_fn", "Nakajima and Mizuno (2026)", "Rewrites of the abstracts by 23 models; Pangram 3.3.2",
         "Rewrites that Pangram calls Human (found: AI or Mixed, as in the study)",
         their_error(lit, "{0} to {1}, by field", "lit_nakajima_miss_low_pct", "lit_nakajima_miss_high_pct"),
         "fn_rewrite_human", 1),
        ("karr_fp", "Karr et al. (2026)", "OpenAlex abstracts of 2013 to 2015; Pangram 3.2",
         "Human texts with a score of 0.5 or more", their_error(lit, "{0}", "lit_karr_fpr_pct"), "fp_50", 2),
        ("karr_fn", "Karr et al. (2026)", "Rewrites of the abstracts by a model; Pangram 3.2",
         "Rewrites with a score below 0.5",
         their_error(lit, "{0} (old abstracts) and {1} (new abstracts)", "lit_karr_miss_old_pct",
                     "lit_karr_miss_new_pct"), "fn_rewrite_50", 1),
        ("lee_fp", "Lee (2026)", "Human passages; Pangram 3.3.2", fp,
         their_error(lit, "{0} of {1} passages", "lit_lee_fp", "lit_lee_fp_n"), "fp_ai", 2),
        ("lee_fn", "Lee (2026)", "Passages that models wrote from a plain prompt; Pangram 3.3.2", fn,
         their_error(lit, "{0} of {1} passages", "lit_lee_miss_plain", "lit_lee_plain_n"), "fn_outline", 1),
        ("russell_news_fp", "Russell et al. (2026)", "US opinion articles published before ChatGPT's release; "
         "Pangram 2", "Human texts that Pangram calls AI or Mixed",
         their_error(lit, "{0} ({1} of {2} articles)", "lit_russell_news_fpr_pct", "lit_russell_news_fp",
                     "lit_russell_news_fp_n"), "fp_flag", 2),
        ("rki_fp", "Russell, Karpinska and Iyyer (2025)", "Nonfiction articles by professional writers; Pangram", fp,
         their_error(lit, "{0}", "lit_rki_fpr_pct"), "fp_ai", 2),
        ("rki_fn", "Russell, Karpinska and Iyyer (2025)", "Nonfiction articles that models wrote; Pangram", fn_mixed,
         missed("lit_rki_found_pct") or "", "fn_outline_human", 1),
        ("saha_fp", "Saha et al. (2026)", "Human peer reviews; Pangram 3.0",
         "Human texts that Pangram calls AI or Mixed", their_error(lit, "{0}", "lit_saha_fpr_pct"), "fp_flag", 2),
        ("saha_fn", "Saha et al. (2026)", "Peer reviews that models wrote; Pangram 3.0", fn,
         missed("lit_saha_found_pct") or "", "fn_outline", 1),
        ("vv_fp", "Van Vlasselaer et al. (2026)", "Human academic papers; Pangram, version not stated",
         "Human texts with more than 20 percent AI text",
         their_error(lit, "{0} of {1} papers", "lit_vv_fp", "lit_vv_fp_n"), "fp_20", 2),
        ("she_fp", "She (2026)", "Biomedical papers of 2021; Pangram", "Human texts that Pangram does not call fully "
         "human", their_error(lit, "{0} of {1} papers", "lit_she_2021_fp", "lit_she_2021_n"), "fp_flag", 2),
        ("adam_fp", "Adam et al. (2026)", "Karr et al.'s original abstracts; Pangram 4", fp,
         their_error(lit, "{0}", "lit_adam_fpr_pct"), "fp_ai", 2),
        ("adam_fn", "Adam et al. (2026)", "Karr et al.'s rewritten abstracts; Pangram 4",
         rw_mixed, missed("lit_adam_recall_pct") or "", "fn_rewrite_human", 1),
        ("pg41_fp", "Pangram Labs, Pangram 4.1 model card (2026)", "English web text; Pangram 4.1", fp,
         their_error(lit, "{0} ({1} of {2} texts)", "lit_pg41_fpr_pct", "lit_pg41_fp", "lit_pg41_fp_n"), "fp_ai", 2),
        ("pg41_fn", "Pangram Labs, Pangram 4.1 model card (2026)", "English texts that 26 models wrote; Pangram 4.1",
         fn_mixed, their_error(lit, "{0} ({1} of {2} texts)", "lit_pg41_fnr_pct", "lit_pg41_fn", "lit_pg41_fn_n"),
         "fn_outline_human", 1),
    ]


# ---- the table

KOBAK_SETS = ("wl_kobak_rare", "wl_kobak_common")
TREND_YEARS = ("2019", "2020", "2021", "2022")   # the straight line for 2025 and 2026


def kobak(a):
    """Kobak et al.'s lower bound on abstracts of the five main journals, by year: for each of their two sets of
    excess style words (291 rare, 10 common; markers/lists), p is the share of abstracts with at least one word of the
    set (data/markers/counts.parquet), the expected share is q = p(Y-2) + 2 max(p(Y-2) - p(Y-3), 0), and the gap is
    p - q. That formula needs both earlier years before ChatGPT's release, so it gives 2024 only; for 2025 and 2026
    the expected share is a straight line fitted on 2019 to 2022 and extended (Holzwarth, Gonzalez-Marquez and Kobak
    2026), and the gap is p minus the line. Returns ({col: mean gap of the two sets}, {set: gap in 2024}), as they
    gave the mean of the two as their final estimate."""
    f = a.data / "data/markers/counts.parquet"
    if not f.exists():
        return {}, {}
    d = pd.read_parquet(f)
    d = d[(d.section == "abstract") & ~d.journal.str.lower().isin(F.sampled_journals(a.cfg))]
    year = d.date_online.astype(str).str[:4]
    gaps, later = {}, {}
    for s in KOBAK_SETS:
        col = s + "__n"
        if col not in d.columns:
            return {}, {}
        p = (d[col] > 0).groupby(year).mean()
        if not {"2021", "2022", "2024"} <= set(p.index):
            return {}, {}
        q = p["2022"] + 2 * max(p["2022"] - p["2021"], 0)
        gaps[s] = float(p["2024"] - q)
        # 2025 and 2026: Holzwarth, Gonzalez-Marquez and Kobak's straight line on the years before the release
        base = [y for y in TREND_YEARS if y in p.index]
        if len(base) >= 2:
            slope, icept = np.polyfit([int(y) for y in base], [p[y] for y in base], 1)
            for y in ("2025", "2026"):
                if y in p.index:
                    later.setdefault(y, []).append(float(p[y] - (icept + slope * int(y))))
    out = {"2024": float(np.mean(list(gaps.values())))}
    out.update({y: float(np.mean(v)) for y, v in later.items() if len(v) == len(KOBAK_SETS)})
    return out, gaps


BOTES_YEARS = ("2020", "2021", "2022")


def logit_fit(x, y, steps=50):
    """Intercept and slope of a logistic regression of y (0 or 1) on x, by Newton's method."""
    X = np.column_stack([np.ones(len(x)), x])
    b = np.zeros(2)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-9 * np.eye(2), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def botes(a):
    """Botes et al.'s estimate on abstracts of the five main journals: the share of abstracts with at least one
    of their 28 words (wl_botes__n of data/markers/counts.parquet, matched on lemmas), the measure of their number,
    for every column: before the cut, 2024 to 2026, and from the cut on. Empty until the marker count has the list."""
    f = a.data / "data/markers/counts.parquet"
    if not f.exists():
        return {}
    d = pd.read_parquet(f)
    if "wl_botes__n" not in d.columns:
        return {}
    d = d[(d.section == "abstract") & ~d.journal.str.lower().isin(F.sampled_journals(a.cfg))]
    year = d.date_online.astype(str).str[:4]
    y = (d.wl_botes__n > 0).astype(float)
    # the same measure as their number (the share of abstracts with at least one of the words), in every column
    cut = F.cut(a.cfg)[:4]
    groups = {"before": year < cut, "after": year >= cut}
    groups.update({col: year == col for col in ("2024", "2025", "2026")})
    return {col: float(y[m].mean()) for col, m in groups.items() if m.any()}


def rows(a):
    lit = literature(a)
    kob, kob_sets = kobak(a)
    bot = botes(a)
    prev = prevalence(a)
    arts = articles(a)
    ex, n_ex = extra_by_period(a, arts) if arts else ({}, {})
    est, floor = estimate(a)

    def ext(k):
        return lambda col: ex.get((k, col))

    def none(_col):
        return None

    pg = "Pangram 4.1, abstract, introduction and background, and general discussion"
    spec = [
        ("gp_any_gen", "Goldsmith-Pinkham (2026)", "NBER and arXiv economics papers; Pangram 3, passages of 250 to 350 "
         "words in the introduction and one body section", "Papers with at least one AI passage",
         theirs(lit, [("{0} (NBER) and {1} (arXiv), years not stated", "lit_gp_nber_pct", "lit_gp_arxiv_pct")]),
         from_prevalence(prev, "articles_any_generated")),
        ("gp_any_ai", "Goldsmith-Pinkham (2026)", "Recent NBER papers; Pangram 4",
         "Papers with at least one AI-generated or AI-assisted passage",
         theirs(lit, [("over {0} (recent NBER papers)", "lit_gp_p4_nber_pct")]),
         from_prevalence(prev, "articles_any_ai")),
        ("gp_published", "Goldsmith-Pinkham (2026)", "Published papers in top economics and finance journals, 200 a "
         "year; Pangram 3", "Papers with at least one AI passage", gp_published(lit),
         from_prevalence(prev, "articles_any_generated")),
        ("gp_all_gen", "Goldsmith-Pinkham (2026)", "arXiv economics papers; Pangram 3",
         "Papers with every passage AI", theirs(lit, [("{0} (arXiv)", "lit_gp_all_windows_arxiv_pct")]),
         from_prevalence(prev, "articles_all_generated")),
        ("ny_any", "Nyarko (2026)", "Articles in 15 top US law reviews; Pangram 3.3.2, chunks of about 4,000 words",
         "Articles with any AI-generated or AI-assisted text",
         theirs(lit, [("{0} (2025)", "lit_nyarko_2025_pct"), ("{0} (2026)", "lit_nyarko_2026_pct")]),
         from_prevalence(prev, "articles_any_ai")),
        ("ny_over5", "Nyarko (2026)", "The same", "Articles with more than 5 percent AI-generated or AI-assisted text",
         theirs(lit, [("{0} (2025)", "lit_nyarko_2025_over5_pct"), ("{0} (2026)", "lit_nyarko_2026_over5_pct")]),
         from_prevalence(prev, "articles_signal_over_5")),
        ("ny_words", "Nyarko (2026)", "The same", "Share of all words that are AI-generated or AI-assisted",
         theirs(lit, [("{0} (2025)", "lit_nyarko_2025_words_pct"), ("{0} (2026)", "lit_nyarko_2026_words_pct")]),
         ext("words_ai")),
    ]
    for band, label in (("0_15", "below 15 percent"), ("15_30", "from 15 to 30 percent"), ("30_70", "from 30 to 70 percent"),
                        ("70_100", "of 70 percent or more")):
        spec.append((f"gb_{band}", "Gartenberg et al. (2026)",
                     "Organization Science submissions, abstracts; Pangram 3.1, word-weighted AI assistance score",
                     f"Texts with a score {label}", gartenberg_share(lit, band),
                     from_prevalence(prev, f"band_{band}")))
    spec += [
        ("ea_flagged", "Elazar and Antoniak (2026)", "arXiv computer science titles and abstracts; Pangram, version "
         "not stated", "Texts that Pangram labels AI or Mixed",
         theirs(lit, [("{0} (non-review papers, 2025)", "lit_elazar_cs_nonreview_2025_pct"),
                      ("{0} (review papers, 2025)", "lit_elazar_cs_review_2025_pct")]),
         ext("texts_flagged")),
        ("karr_50", "Karr et al. (2026)", "OpenAlex abstracts in four fields; Pangram 3.2",
         "Texts with an AI assistance score of at least 0.5",
         theirs(lit, [("{0} (outside STEM, abstracts of 2023 to 2025)", "lit_karr_nonstem_pct"),
                      ("{0} (STEM)", "lit_karr_stem_pct")]),
         ext("texts_score_50")),
        ("liang", "Liang et al. (2025)", "Abstracts of 1.1 million papers; distributional estimate",
         "Share of sentences substantially modified by a language model (abstracts)",
         theirs(lit, [("{0} (computer science, September 2024)", "lit_liang_cs_abstracts_pct"),
                      ("{0} (mathematics)", "lit_liang_math_abstracts_pct"),
                      ("{0} (Nature portfolio)", "lit_liang_nature_abstracts_pct")]),
         est),
        ("kobak", "Kobak et al. (2025)", "15 million biomedical abstracts; excess style words",
         "Abstracts with an excess word, observed minus expected share",
         theirs(lit, [("at least {0} (2024)", "lit_kobak_2024_pct")]),
         (lambda col: (kob[col], np.nan, np.nan) if col in kob else None) if kob else None),
        ("botes", "Botes et al. (2026)", "Psychology abstracts; AI-associated words",
         "Abstracts with at least one AI-associated word",
         theirs(lit, [("{0} (2024)", "lit_botes_2024_pct"), ("{0} (2022)", "lit_botes_2022_pct")]),
         (lambda col: (bot[col], np.nan, np.nan) if col in bot else None) if bot else None),
    ]
    out, keys = [], {}
    before = ({p for p, x in P.article_table(a.data, a.cfg, a.data / "data/census/census.csv").items()
               if x["period"] == "before"} if (a.data / "data/pangram/items.jsonl").exists() else set())
    errs = error_rates(scored_texts(a, before))
    for rid, study, texts, measure, their, ours in spec:
        r = {"Study": study, "Texts and detector": texts, "Measure": measure, "Their number (percent)": their}
        for col in COLS:
            if ours is None:
                r[COL_NAMES[col]] = NOT_YET if col == "2024" else ""
                continue
            v = ours(col)   # a Pangram share comes with its interval only while some stratum is incomplete
            digits = 2 if rid == "ny_words" else 1   # each key has the decimals that the table prints
            r[COL_NAMES[col]] = cell(v, digits)
            if ours is est and col == "before" and r[COL_NAMES[col]]:
                # the distributional estimate's false-positive rate is that of the articles of 2022 only
                r[COL_NAMES[col]] += f" ({EST_PERIOD['before']})"
            if v is not None and not pd.isna(v[0]):
                keys[f"t3_{rid}_{col}"] = round(100 * v[0], digits)
                if not pd.isna(v[1]):
                    keys[f"t3_{rid}_{col}_lo"] = round(100 * v[1], digits)
                    keys[f"t3_{rid}_{col}_hi"] = round(100 * v[2], digits)
        out.append(r)
    for rid, study, texts, measure, their, test, digits in error_spec(lit):
        r = {"Study": study, "Texts and detector": texts, "Measure": measure, "Their number (percent)": their}
        r.update({COL_NAMES[c]: "" for c in COLS})
        if test in errs:
            k, n = errs[test]
            r[COL_NAMES["before"]] = count_cell(errs[test], digits)
            keys[f"t3_{rid}_before"] = round(100 * k / n, digits)
            keys[f"t3_{rid}_k"] = k
            keys[f"t3_{rid}_n"] = n
        out.append(r)
    for col in COLS:
        g = prev[(prev.measure == "articles_any_ai") & (prev.period == col)]
        if len(g):
            keys[f"t3_n_{col}"] = int(g.n_articles.iloc[0])
        if col in n_ex and len(g) and n_ex[col] != int(g.n_articles.iloc[0]):
            print(f"warning: {n_ex[col]} scored articles for {col}, results/pangram/prevalence.csv has "
                  f"{int(g.n_articles.iloc[0])}; the computed rows are newer than that file", file=sys.stderr)
    if floor is not None:
        keys["t3_liang_floor"] = round(100 * floor[0], 1)
        keys["t3_liang_floor_lo"] = round(100 * floor[1], 1)
        keys["t3_liang_floor_hi"] = round(100 * floor[2], 1)
    for s, g in kob_sets.items():
        keys[f"t3_{s.removeprefix('wl_')}_2024"] = round(100 * g, 1)
    lit = dict(lit, _kobak_sets=kob_sets, _botes=bool(bot))
    return pd.DataFrame(out), keys, floor, lit


def note(floor=None, lit=None):
    """The note under Table 3, the text. How each study's measure was computed on our articles is in Web
    Appendix J.7."""
    return (
        'Percent. Our values cover the census of the seven marketing journals, by the year in which an article '
        'was first published online, except the rows of Kobak et al. and of Botes et al., '
        'which cover the abstracts of JCR, JCP, JMR, JM and Marketing Science. The column for 2019 to 2022 '
        'gives our level before any article could have been written with ChatGPT, against which the later '
        'columns are read; for the distributional estimate of Liang et al., it gives the articles of 2022 only, '
        'the false-positive rate of the estimate. The last column gives our value for the year that the study '
        'measured, named in parentheses, or for every article online from January 1, 2023 where the study '
        'measured the years after the release together. For Kobak et al., we computed the value of 2024 with '
        'their formula, which needs the two years before the release, and the value of 2026 against a straight '
        'line fitted on 2019 to 2022 (Holzwarth, González-Márquez and Kobak 2026); because we computed the '
        'expected shares in two ways, the value of 2026 is not comparable with that of 2024. '
        "Our Pangram values are the census's shares estimated from the articles that Pangram scored, weighted"
        ' by journal and half-year, with 95 percent intervals that include the finite-population correction; '
        'a value with every article scored has no interval. Our distributional estimate is given with a 95 '
        'percent interval from bootstrap samples of articles. The studies differ from ours in three ways. The'
        " Pangram studies used Pangram 2, 3, 3.1, 3.2, 3.3.2 or 4, or Pangram's interface of May 2025, or did"
        ' not say which version, while we, like the model card of Pangram 4.1, used Pangram 4.1. Most of the '
        'studies that measured use scored abstracts, Goldsmith-Pinkham scored the introduction and one body '
        'section, and Nyarko the whole article, while we scored two texts of each article: the abstract, '
        'introduction and conceptual background together, and the general discussion. Goldsmith-Pinkham '
        'scored working papers, Gartenberg et al. submissions, and Elazar and Antoniak papers posted '
        "on arXiv, while we scored published articles. In the rows on Pangram's errors, each text has one "
        'score, and we give the number of texts in parentheses. Our human texts are the texts of the articles'
        ' that appeared online from 2019 to 2022. Our texts written by a model are the paragraphs that'
        ' an LLM wrote from an outline of a paragraph published in those years or, in the rows on '
        'rewrites, the paragraphs that an LLM rewrote; because these paragraphs come from articles of that '
        'period, their values are in the column for 2019 to 2022. In Web Appendix I.7, we give, row by row, '
        "how we computed each study's measure on the articles of the census. ").strip()


# each study's main measure (Study, the start of Measure), in the order the text cites them, with the year that the
# study measured (the text compares that year); "after" where the study measured the years after the release as a whole
MAIN = [("Goldsmith-Pinkham", "Papers with at least one AI passage", "2025"),
        ("Goldsmith-Pinkham", "Papers with at least one AI-generated or AI-assisted passage", "2025"),
        ("Nyarko", "Articles with any AI-generated or AI-assisted text", "2025"),
        ("Gartenberg", "Texts with a score of 70 percent or more", "after"),
        ("Elazar and Antoniak", "Texts that Pangram labels AI or Mixed", "2025"),
        ("Karr", "Texts with an AI assistance score", "after"),
        ("Liang", "", "2024"), ("Kobak", "", "2024"), ("Botes", "", "2024")]
THEIR_YEAR = "Ours, the year they measured"


def short(t):
    """The first row of each main measure, in six columns: the last is ours in the year that the study measured."""
    cols = ["Study", "Measure", "Their number (percent)", "Ours, 2019 to 2022", "Ours, 2026"]
    picked, year = [], []
    for study, measure, y in MAIN:
        m = t[t.Study.astype(str).str.startswith(study) & t.Measure.astype(str).str.startswith(measure)]
        if len(m):
            picked.append(m.index[0])
            v = m.iloc[0].get(COL_NAMES[y], "")
            v = "" if pd.isna(v) or str(v).strip() == "" else str(v)
            year.append(f"{v} ({'from 2023' if y == 'after' else y})" if v else "")
    s = t.loc[picked, [c for c in cols if c in t.columns]].reset_index(drop=True)
    s[THEIR_YEAR] = year
    return s


def main(argv=None):
    a = F.args(sys.argv[1:] if argv is None else argv, __doc__)
    kept = {}

    def table(a):
        t, kept["keys"], floor, lit = rows(a)
        kept["note"] = note(floor, lit)
        return t

    # the published studies' values and ours, by period: no row names an article
    t = F.frame(a, "web_appendix_table_i7", table)
    keys = F.values(a, "web_appendix_table_i7_numbers", lambda a: kept["keys"])
    text = F.values(a, "web_appendix_table_i7_note", lambda a: {"note": kept["note"]})["note"]
    import web_appendix_tables as W
    d = Path(a.out) / "paper" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    title = "EACH PUBLISHED STUDY'S MEASURE OF AI TEXT, BESIDE OURS COMPUTED THE SAME WAY"
    # the printed table: one row for each study's main measure, in six columns; every row is in the full CSV
    (d / "full").mkdir(exist_ok=True)
    t.to_csv(d / "full" / "wa-i7.csv", index=False)
    small = short(t)
    n_err = len(error_spec({}))
    text = (text + " The table gives each study's main measure; results/tables/wa-i7.csv in the data and code that "
            f"accompany the article contains every row ({len(t):,} rows), among them the {n_err} rows on Pangram's "
            "errors, each study's rate beside ours on the same test.").strip()
    (d / "wa_I7.md").write_text(W.markdown("WA-I7", title, small, text), encoding="utf-8")
    small.to_csv(d / "wa_I7.csv", index=False)
    keys["wa_j7_rows"] = int(len(t))
    F.write_numbers(a.out, "web_appendix_table_i7", SCRIPT, keys)
    print(f"web_appendix_table_i7: {len(t)} rows, {len(keys)} numbers")
    return keys


if __name__ == "__main__":
    main()
