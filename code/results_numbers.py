"""Table 1 of the paper: every measure side by side.

    python code/results_numbers.py [--data <folder>] [--out <folder>]

Writes paper/numbers/results_numbers.json with one key t2_<row>_<column> for each cell, as printed (one decimal for a
percentage, two for an index or a rate). A cell whose input does not exist yet is left out, so the paper's build lists
it as pending. Columns:
  base   before ChatGPT's release: Pangram, the markers and the statements on the articles online
         from the window's start to the day before the release; the distributional estimate on the articles held out
         from its fit (2022, its false-alarm level), because the years of the fit cannot test it
  late   the latest half-year (2026H2)
  orig, proof, edit, rewr, outl   the edited paragraphs as published and after proofreading, language editing,
         rewriting and writing from an outline, all models pooled
Rows: Pangram (pg_gen, pg_assist; pg_art_gen and pg_art_ai, the share of articles with any AI-generated window and with
any AI-generated or AI-assisted window, from code/pangram_prevalence.py, and of paragraphs in the edited columns;
pg_corr_late_low and _high, and pg_corr_late_outl with the outline detection rate; pg_fn_gen and pg_fn_ai, the
false-negative rates on model-edited paragraphs (proof, edit, rewr, outl); pg_sent_gen, pg_sent_assist, pg_para_any and pg_para_most, the share of sentences in
AI-generated and in AI-assisted windows and of paragraphs with any and with mostly AI-generated sentences, from
code/pangram_levels.py, in the first two columns only), the distributional estimate (de_front, de_gd,
de_openai, de_anthropic, de_google, de_adj, de_crop; de_floor_late), the markers (mk_dash, mk_parser,
mk_index, mk_excess, mk_bound) and printed statements of AI use (disc).

The number of articles, texts or paragraphs behind each group of rows and column: t2_n_<group>_<column> (groups pg,
de, mk, disc).

For the Results text, from the same files: res_corr_de_pg, res_corr_de_index and res_corr_pg_index, Pearson's
correlation of the group values over the journal and half-year groups after the release (the estimate for the abstract,
introduction and conceptual background, Pangram's share of these sections' words in AI-generated windows, and the
marker index of these sections), with the number of
groups in res_corr_<pair>_n; and res_first_half_de, res_first_half_pg and res_first_half_index, the first half-year
after the release whose 95 percent interval (all journals) lies wholly above that measure's level before the release
(the estimate: the 2022 articles left out of the fit; Pangram: the articles online before the release; the index: the half-years
up to the release pooled), as "the first half of 2023".
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
import pangram_levels as L  # noqa: E402
import pangram_prevalence as P  # noqa: E402
import pangram_tables as PT  # noqa: E402
from common import scored  # noqa: E402

SCRIPT = "code/results_numbers.py"
TASK_COL = {"original": "orig", "proofread": "proof", "edit": "edit", "rewrite": "rewr", "liang": "outl"}
CONDITION_COL = {"original": "orig", "proofread": "proof", "language_edit": "edit", "rewrite": "rewr",
                 "outline": "outl"}
# the estimate's rows: (section, family of the reference paragraphs, vocabulary); 'adjectives' is the main vocabulary
# of Liang and colleagues' paper on peer reviews (2024)
ESTIMATE_ROWS = {"de_front": ("front", "pooled", "all"), "de_gd": ("general_discussion", "pooled", "all"),
                 "de_openai": ("front", "chatgpt", "all"), "de_anthropic": ("front", "claude", "all"),
                 "de_google": ("front", "gemini", "all"), "de_adj": ("front", "pooled", "adjectives")}
# Table 2 has no rows for the open detectors; src/detectors/correlation.py reads this map of each detector to its
# key stem
DETECTOR_ROW = {"binoculars": "od_bino", "fast_detectgpt": "od_fdg", "econ_ai_detector": "od_gp",
                "desklib": "od_desk", "gpttrace": "od_gtr", "radar": "od_radar", "tmr": "od_tmr",
                "fakespot": "od_fakespot", "superannotate": "od_superannotate", "hc3": "od_hc3",
                "openai_gpt2": "od_gpt2"}
# no row for the index without the dash (index_no_dash): no kept marker is a dash, so it equals the index; the em
# dash keeps its own rate row
MARKER_ROW = {"em_dash": "mk_dash", "index_grammar": "mk_parser", "index": "mk_index"}
NOT_A_STATEMENT = {"none found", "not a statement of use"}
WRITING = "writing"   # the statements row counts use for writing only, as Figure WA-F1 does (one definition); an article
# whose highest call is 'translation' (census/statements_v2_to_read.py) is read but not counted as writing


def finite(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and np.isfinite(float(v))


class Cells(dict):
    """The printed cells, and n: for each group of rows and column, the number of articles, texts or paragraphs
    behind it (the largest over the group's rows), for the table's note."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.n = {}

    def count(self, group, col, n):
        if finite(n) and n > 0:
            self.n[(group, col)] = max(int(n), self.n.get((group, col), 0))

    def pct(self, key, v):
        if finite(v):
            self[key] = f"{float(v) * 100:.1f}"

    def two(self, key, v):
        if finite(v):
            self[key] = f"{float(v):.2f}"


def latest(cfg):
    """The latest half-year, its heading with its first and last days ('July 1 to December 1, 2026') and its first day
    ('July 1, 2026'). The window's end is its last day (common/settings.py reads the window inclusively, and the census
    has an article of December 1, 2026), so a half-year cut by the window ends on that day."""
    from common import settings as S
    h = F.halves(cfg)[-1]
    y, k = int(h[:4]), h[-1]
    start = pd.Timestamp(year=y, month=1 if k == "1" else 7, day=1)
    end = min(pd.Timestamp(year=y, month=6 if k == "1" else 12, day=30 if k == "1" else 31),
              pd.Timestamp(S.as_date(cfg["window"]["end"])))
    return h, f"{start:%B} {start.day} to {end:%B} {end.day}, {y}", f"{start:%B} {start.day}, {start.year}"


# ---------------------------------------------------------------------------------------------------------------------

def ratio(g, col):
    """The share of words: sum of w col over sum of w words, w being each window's expansion weight (1 without)."""
    w = g["w"] if "w" in g.columns else 1.0
    den = (w * g.words).sum() if len(g) else 0
    return (w * g[col]).sum() / den if den > 0 else np.nan


PAIRED_MIN = 100   # below this many paragraphs with every version scored, each version is paired on its own


def paragraph_of(key, task):
    """The paragraph an edited text comes from: its key without the set, the kind of editing and, for an edited
    version, the model ('edited|<task>|[<model>|]<doi>|<part>|p<n>' gives '<doi>|<part>|p<n>')."""
    parts = key.split("|")
    return "|".join(parts[2:] if task == "original" else parts[3:])


def paired(ed, c):
    """The edited paragraphs that Pangram's columns compare: those whose original and every kind of editing were
    scored, so that each column is the same paragraphs. If fewer than PAIRED_MIN have all of them, each kind of editing
    keeps the paragraphs whose original was also scored, and the original column keeps those with at least one
    version. The originals scored without that condition are kept apart (t2_pg_*_orig_all, t2_n_pg_orig_all), for the
    text to cite."""
    ed = ed.assign(para=[paragraph_of(k, t) for k, t in zip(ed.key, ed.task)])
    have = ed.groupby("task").para.apply(set).to_dict()
    tasks = [t for t in TASK_COL if t in have]
    orig = ed[ed.task == "original"]
    if len(orig):
        c.pct("t2_pg_gen_orig_all", ratio(orig, "w_generated"))
        c.pct("t2_pg_assist_orig_all", ratio(orig, "w_assisted"))
        c["t2_n_pg_orig_all"] = int(orig.para.nunique())
    if "original" not in have:
        return ed
    full = set.intersection(*(have[t] for t in tasks))
    if len(full) >= PAIRED_MIN:
        out = ed[ed.para.isin(full)]
    else:
        versions = [t for t in tasks if t != "original"]
        keep = [ed[(ed.task == t) & ed.para.isin(have[t] & have["original"])] for t in versions]
        any_version = set().union(*(have[t] for t in versions)) if versions else set()
        keep.append(orig[orig.para.isin(any_version)])
        out = pd.concat(keep)
    c.pg_keep = out.groupby("task").para.apply(set).to_dict()   # the same paragraphs for the sentence rows
    return out


def pangram(a, c, late):
    try:
        art = PT.with_words(PT.windows(a))
    except PT.Skip:
        return
    groups = {"base": art[art.before], "late": art[art.half == late]}
    try:
        every = PT.with_words(PT.windows(a, "edited"))
        # every paragraph that Pangram scored for each kind, whether or not it scored the paragraph's other versions
        for t, col in TASK_COL.items():
            c[f"t2_n_pg_every_{col}"] = int(every[every.task == t].key.nunique())
        ed = paired(every, c)
        groups.update({col: ed[ed.task == t] for t, col in TASK_COL.items() if (ed.task == t).any()})
    except PT.Skip:
        ed = None
    for col, g in groups.items():
        c.count("pg", col, g.paper.nunique())
        c.pct(f"t2_pg_gen_{col}", ratio(g, "w_generated"))
        c.pct(f"t2_pg_assist_{col}", ratio(g, "w_assisted"))
    # the same shares on the abstract, introduction and conceptual background alone, the text of the distributional
    # estimate's de_front row, so that the two measures are compared on the same text (Gemini's second read, row 12)
    for col in ("base", "late"):
        g = groups[col]
        g = g[g["item"] == "front"] if "item" in g.columns else g.iloc[0:0]
        if len(g):
            c.pct(f"t2_pg_gen_front_{col}", ratio(g, "w_generated"))
            c.pct(f"t2_pg_assist_front_{col}", ratio(g, "w_assisted"))
    # the share of articles with at least one AI-generated window (pg_art_gen) and with at least one AI-generated or
    # AI-assisted window (pg_art_ai): code/pangram_prevalence.py's measures on its own article table; for the
    # edited paragraphs, each paragraph is one text and the same rule is applied to its windows
    # the seven journals, each article weighted by N_h / n_h in its journal and half-year (the census's share)
    arts = P.weighted_articles(a.data, a.cfg, a.data / "data/census/census.csv",
                               lambda d, launch: "before" if d < launch else F.half_of(d))
    for col, period in (("base", "before"), ("late", late)):
        group = [x for x in arts if x["period"] == period]
        if group:
            m = P.measures(group)
            c.pct(f"t2_pg_art_gen_{col}", m["articles_any_generated"])
            c.pct(f"t2_pg_art_ai_{col}", m["articles_any_ai"])
    for col, g in groups.items():
        if col not in ("base", "late") and len(g):
            per = g.groupby("key").kind
            found_gen = per.apply(lambda k: (k == "generated").any()).mean()
            found_ai = per.apply(lambda k: (k != "human").any()).mean()
            c.pct(f"t2_pg_art_gen_{col}", found_gen)
            c.pct(f"t2_pg_art_ai_{col}", found_ai)
            if col != "orig":
                # the false-negative rates on model-edited paragraphs: the share with no AI-generated window, and
                # with no AI-generated or AI-assisted window (100 minus the two rows above)
                c.pct(f"t2_pg_fn_gen_{col}", 1 - found_gen)
                c.pct(f"t2_pg_fn_ai_{col}", 1 - found_ai)
    # the AI-generated share of the latest half-year corrected for false alarms and detection under each kind of
    # editing (Web Appendix G.2), lowest and highest
    if ed is not None and len(groups["late"]) and len(groups["base"]):
        fa = ratio(groups["base"], "w_generated")
        obs = ratio(groups["late"], "w_generated")
        got = [float(PT.rogan_gladen(obs, fa, ratio(ed[ed.task == t], "w_generated")))
               for t in TASK_COL if t != "original" and (ed.task == t).any()]
        got = [v for v in got if finite(v)]
        if got:
            c.pct("t2_pg_corr_late_low", min(got))
            c.pct("t2_pg_corr_late_high", max(got))
        # the corrected share with the detection rate of paragraphs written from an outline, the one kind of
        # editing for which the correction stays inside 0 to 100 (proofreading leaves it undefined, and language
        # editing and rewriting push it to 100); this value replaces the lowest and highest in Table 2
        outl = [t for t, col in TASK_COL.items() if col == "outl" and (ed.task == t).any()]
        if outl:
            v = float(PT.rogan_gladen(obs, fa, ratio(ed[ed.task == outl[0]], "w_generated")))
            if finite(v):
                c.pct("t2_pg_corr_late_outl", v)
    pangram_levels(a, c, late)


LEVEL_ROW = {"sentences_generated": "pg_sent_gen", "sentences_assisted": "pg_sent_assist",
             "paragraphs_any_generated": "pg_para_any", "paragraphs_mostly_generated": "pg_para_most"}


def pangram_levels(a, c, late):
    """Pangram at the sentence and paragraph level (code/pangram_levels.py's articles and measures, the seven
    journals, each article weighted by N_h / n_h), before the release and in the latest half-year. The edited
    paragraphs have no such cells."""
    try:
        census = a.data / "data/census/census.csv"
        arts = P.weigh(L.article_units(a.data, a.cfg, census, lambda d, launch: "before" if d < launch
                                       else F.half_of(d), later=True), P.half_population(a.cfg, census))
    except (FileNotFoundError, OSError):
        return   # the saved result pages (data/pangram/raw) do not exist yet
    for col, period in (("base", "before"), ("late", late)):
        group = [x for x in arts if x["period"] == period]
        if group:
            c.count("pgl", col, len(group))
            for k, v in L.measures(group).items():
                c.pct(f"t2_{LEVEL_ROW[k]}_{col}", v)
    # the share of sentences on the abstract, introduction and conceptual background alone, the text and the unit of
    # the distributional estimate's de_front row (the Opus second read, rows 2 and 28)
    front = P.weigh(L.article_units(a.data, a.cfg, census, lambda d, launch: "before" if d < launch else F.half_of(d),
                                    later=True, items=("front",)), P.half_population(a.cfg, census))
    for col, period in (("base", "before"), ("late", late)):
        group = [x for x in front if x["period"] == period]
        if group:
            m = L.measures(group)
            c.pct(f"t2_pg_sent_gen_front_{col}", m["sentences_generated"])
            c.pct(f"t2_pg_sent_assist_front_{col}", m["sentences_assisted"])
    # the edited paragraphs, by the same rules: every text of a kind of editing pooled over the models, each text
    # weighing by its sentences and paragraphs
    units = L.edited_units(a.data)
    keep = getattr(c, "pg_keep", None)   # the paragraphs of the words rows (paired()), so that both blocks match
    for t, col in TASK_COL.items():
        group = [u for u in units if u["task"] == t
                 and (keep is None or paragraph_of(u.get("key", ""), t) in keep.get(t, set()))]
        if group:
            c.count("pgl", col, len(group))
            for k, v in L.measures(group).items():
                c.pct(f"t2_{LEVEL_ROW[k]}_{col}", v)


def estimate(a, c, late):
    f = F.source(a.data, "data/estimate/llm_modified_share.csv")
    if f.exists():
        d = F.estimate_rows(pd.read_csv(f))
        pooled = F.pooled_journal(d)

        def one(section, family="pooled", vocabulary="all", period=None, col=None):
            # the seven journals pooled (journal 'all', F.pooled_journal), every checked article
            r = d[(d.section == section) & (d.family == family) & (d.vocabulary == vocabulary) & (d.period == period)]
            r = r[r.journal == pooled] if (r.journal == pooled).any() else r[r.journal == "all"]
            if len(r) != 1:
                return np.nan
            if col and "n_articles" in r.columns:
                c.count("de", col, r.n_articles.iloc[0])
            return float(r.alpha_mle.iloc[0])

        for row, (sec, fam, voc) in ESTIMATE_ROWS.items():
            c.pct(f"t2_{row}_base", one(sec, fam, voc, "2022", "base"))
            c.pct(f"t2_{row}_late", one(sec, fam, voc, late, "late"))
            # the shift above the same row's value of 2022, the quantity that the Results read as LLM use
            c.pct(f"t2_{row}_shift_late", one(sec, fam, voc, late) - one(sec, fam, voc, "2022"))
        c.pct("t2_de_floor_late", one("front", period=late) - one("front", period="2022"))
        # the same shift for the general discussion, above its own 2022 value (DECISIONS.md, Dec 2, 11:12 PM)
        c.pct("t2_de_gd_floor_late", one("general_discussion", period=late) - one("general_discussion", period="2022"))
    f = F.source(a.data, "data/estimate/article_characteristics.csv")
    if f.exists():
        ch = pd.read_csv(f)
        ch = ch[(ch.characteristic == "equal_crop") & (ch.section == "front") & (ch.family == "pooled")
                & (ch.vocabulary == "all") & (ch.journal == F.pooled_journal(ch))]
        if len(ch):
            ch = F.estimate_rows(ch)
            for col, p in (("base", "2022"), ("late", late)):
                r = ch[ch.period == p]
                if len(r) == 1:
                    c.pct(f"t2_de_crop_{col}", r.alpha_mle.iloc[0])


def edited_scores(a, c):
    """The edited set's scores pooled over the editing models (data/edited/scores.csv, model 'all'): the estimate
    for each row of ESTIMATE_ROWS, read by the file's section, family and vocabulary columns (a file without them gives
    the front, pooled, every word), and the marker index."""
    f = a.data / "data/edited/scores.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    if "model" in d.columns:
        d = d[d.model == "all"]
    for col, v in (("section", "front"), ("family", "pooled"), ("vocabulary", "all")):
        d[col] = d[col].fillna(v).astype(str).replace("", v) if col in d.columns else v
    d = F.one_row_per(d, ["measure", "condition", "section", "family", "vocabulary"])
    for _, r in d.iterrows():
        col = CONDITION_COL.get(r.condition)
        if col is None:
            continue
        n = r.get("n_paragraphs", np.nan)
        if r.measure == "estimate":
            row = next((k for k, v in ESTIMATE_ROWS.items() if v == (r.section, r.family, r.vocabulary)), None)
            if row:
                c.pct(f"t2_{row}_{col}", r.value)
                c.count("de", col, n)
        elif r.measure == "marker_index" and (r.section, r.family, r.vocabulary) == ("front", "pooled", "all"):
            c.two(f"t2_mk_index_{col}", r.value)
            c.count("mk", col, n)


def word_excess(a, c, late):
    """Texts with a marker word: the excess over the projection (q - p, in points) and the lower bound
    (q - p) / (1 - p) of the latest half-year, averaged over the kept words (data/markers/word_excess.csv; each word
    has the same articles in a half-year, so the mean is unweighted)."""
    f, t = a.data / "data/markers/word_excess.csv", a.data / "data/markers/signs_tested.csv"
    if not f.exists() or not t.exists():
        return
    tested = pd.read_csv(t)
    kept = set(tested.sign[tested.kept.astype(str).str.lower().isin(["true", "1", "yes"])])
    d = pd.read_csv(f)
    g = d[(d.period == late) & d.sign.isin(kept)]
    if len(g):
        c.pct("t2_mk_excess_late", g.excess.mean())
        c.pct("t2_mk_bound_late", g.bound.mean())


EDITED_INDEX_SEED = 20261201   # signtest.run's seed; it moves only the intervals, which Table 2 does not print


def edited_markers(a, c):
    """The marker rows on the edited paragraphs of the front (abstract, introduction, theory), each kind of editing
    pooled over the models, by the markers step's own rules (src/markers/signtest.py):
      mk_dash     the em dash per 1,000 words, the paragraphs' matches over their words (as cell_rates pools articles)
      mk_index, mk_parser   the mean of each version of the index (every kept marker, the parser's features alone), each paragraph scored by a fit that left out its own source
                  article (signtest.edited_index, on the markers kept by the test and not reversed in 2025 and 2026)
      mk_excess, mk_bound   the kept words' mean excess over the same paragraphs as published, and its bound
                  (data/markers/word_excess_edited.csv)"""
    m = a.data / "data/markers"
    e_f, t_f = m / "edited.parquet", m / "signs_tested.csv"
    if not e_f.exists() or not t_f.exists():
        return
    sys.path.insert(0, str(a.data / "src" / "markers"))
    sys.path.insert(0, str(a.data / "src"))
    import signtest as ST
    e = pd.read_parquet(e_f)
    e = e[e.task.isin(TASK_COL) & e.section.isin(ST.FRONT)]
    for t, col in TASK_COL.items():
        g = e[e.task == t]
        if len(g) and "em_dash__n" in g.columns and g.words.sum() > 0:
            c.two(f"t2_mk_dash_{col}", 1000 * g["em_dash__n"].sum() / g.words.sum())
            c.count("mk", col, len(g))
    tested = pd.read_csv(t_f)
    kept = tested.kept.astype(str).str.lower().isin(["true", "1", "yes"])
    rev = tested.get("reversed_2025_2026", pd.Series([np.nan] * len(tested))).fillna("").astype(str).str.strip() != ""
    in_index = list(tested.sign[kept & ~rev])
    import pyarrow.parquet as pq
    cols = set(pq.read_schema(m / "counts.parquet").names) if (m / "counts.parquet").exists() else set(e.columns)
    signs = ST.sign_table(ST.load_inventory(), cols)
    in_index = [s for s in in_index if s in signs]
    for name, row in (("index", "mk_index"), ("index_grammar", "mk_parser")):
        vs = ST.variant_signs(name, in_index, signs)
        if not vs:
            continue
        d = ST.edited_index(vs, signs, m, a.cfg, np.random.default_rng(EDITED_INDEX_SEED), 200)
        d = d[(d.model == "all") & (d.family.fillna("") == "") & (d.section == "front")]
        for _, r in d.iterrows():
            if r.condition in TASK_COL:
                c.two(f"t2_{row}_{TASK_COL[r.condition]}", r.value)
    w_f = m / "word_excess_edited.csv"
    if w_f.exists():
        w = pd.read_csv(w_f)
        w = w[w.kept.astype(str).str.lower().isin(["true", "1", "yes"]) & w.sign.isin(set(tested.sign[~rev]))
              & (w.model == "all") & (w.family.fillna("") == "") & (w.section == "front")]
        for t, col in TASK_COL.items():
            g = w[w.condition == t]
            if len(g):
                c.pct(f"t2_mk_excess_{col}", g.excess.mean())
                c.pct(f"t2_mk_bound_{col}", g.bound.mean())


def markers(a, c, late, launch_half):
    f = F.path(a, "data/markers/rates.csv")   # with no value for a group of fewer than 5 articles
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[(d.journal == "all") & (d.section == "front") & d.sign.isin(MARKER_ROW)]
    hs = F.halves(a.cfg)
    before = [h for h in hs if h <= launch_half]
    for sign, row in MARKER_ROW.items():
        g = d[d.sign == sign]
        if g.empty:
            continue
        c.two(f"t2_{row}_base", pooled_before(g, before))
        if "articles" in g.columns:
            c.count("mk", "base", g[g.period.isin(before)].articles.sum())
        r = g[g.period == late]
        if len(r) == 1:
            c.two(f"t2_{row}_late", r.rate.iloc[0])
            if "articles" in r.columns:
                c.count("mk", "late", r.articles.iloc[0])


def disclosure(a, c, late):
    f = a.data / "data/census/census.csv"
    if not f.exists():
        return
    cen = pd.read_csv(f, low_memory=False)
    if "ai_statement_kind" not in cen.columns:
        return
    keep = scored.articles(a.cfg, f)
    cen = cen[cen.doi.astype(str).str.replace("/", "_").str.lower().isin(keep)]
    cen = cen[cen.ai_statement_kind.notna()]  # only articles whose statement was read
    dates = cen.date_online.astype(str).str[:10]
    states = cen.ai_statement_kind.astype(str).str.lower() == WRITING
    for col, m in (("base", dates < F.cut(a.cfg)), ("late", dates.map(F.half_of) == late)):
        if m.any():
            c.pct(f"t2_disc_{col}", states[m].mean())
            c.count("disc", col, int(m.sum()))


# ---------------------------------------------------------------------------------------------------------------------
# The note under Table 1, written from the same counts (paper/tables/table1_note.md)

NOTE_ROWS = [("pg", "Pangram 4.1, words and articles (seven journals, weighted by journal and half-year)"),
             ("pgl", "Pangram 4.1, sentences and paragraphs (seven journals, weighted by journal and half-year)"),
             ("de", "Distributional estimate"), ("mk", "Markers"),
             ("disc", "Statements of AI use")]
NOTE_COLS = ["base", "late", "orig", "proof", "edit", "rewr", "outl"]


def us_date(d):
    return f"{d:%B} {d.day}, {d.year}"


def note(a, c, label):
    from common import settings as S
    start = S.as_date(a.cfg["window"]["start"])
    end = S.as_date(a.cfg["window"]["end"])
    launch = pd.Timestamp(S.as_date(str(a.cfg["chatgpt_launch"])))
    h = F.halves(a.cfg)[-1]
    late_start = pd.Timestamp(year=int(h[:4]), month=1 if h.endswith("H1") else 7, day=1)
    text = [
        "TABLE 1 NOTE",
        "",
        f"Note: Before release: articles online from {us_date(start)}, to "
        f"{us_date(launch - pd.Timedelta(days=1))}; for the distributional estimate, the articles online from "
        f"2022, which were left out when its reference distributions were fitted. {label}: "
        f"articles online from {us_date(late_start)}, to {us_date(end)}. As published: "
        "paragraphs of articles "
        "online before the release, as printed; the next four columns give the same paragraphs after a language "
        "model proofread them, edited their language, rewrote them, or wrote them from an outline, with the three "
        "model families together. Pangram's rows give the share of words in passages with each label and the share "
        "of articles with at least one such passage (in the last five columns, of paragraphs), and, in the first two "
        "columns, the share of sentences in each kind of passage and of paragraphs with any and with mostly "
        "AI-generated sentences; the distributional "
        "estimate gives the share of sentences; the statements row gives the share of articles "
        "whose text states that AI was used to write or edit it. "
        "The marker indexes are probabilities, and em dashes are counted per thousand words. The numbers of "
        "articles, texts or paragraphs behind each column are below (the largest over a group's rows).",
        "",
        "| Measures | Before release | " + label + " | As published | Proofreading | Language editing | Rewriting "
        "| From an outline |",
        "|---|" + "---:|" * len(NOTE_COLS),
    ]
    for key, name in NOTE_ROWS:
        cells = [f"{c.n[(key, col)]:,}" if (key, col) in c.n else "" for col in NOTE_COLS]
        text.append(f"| {name} | " + " | ".join(cells) + " |")
    pairs = [k for k in ("res_corr_de_pg", "res_corr_de_index", "res_corr_pg_index") if k in c]
    if pairs:
        ns = sorted({c[k + "_n"] for k in pairs})
        text += ["", "Correlations in the text: Pearson's r on the values of the journal and half-year groups after "
                 f"the release ({' to '.join(str(n) for n in (ns[0], ns[-1])) if len(ns) > 1 else ns[0]} groups)."]
    return "\n".join(text) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# The Results text: how the three measures move together, and when each first rose above its level before the release

def pooled_before(g, before):
    """A marker rate over the half-years before the release, weighted by words (by sections for the index)."""
    b = g[g.period.isin(before)].dropna(subset=["rate"])
    if b.empty:
        return np.nan
    is_value = "unit" in b.columns and (b.unit.astype(str) == "value").all()
    w = b["sections" if is_value else "words"] if {"sections", "words"} <= set(b.columns) else None
    return float(np.average(b.rate, weights=w)) if w is not None and w.sum() > 0 else float(b.rate.mean())


def three_series(a, launch_half):
    """For the estimate of the front, Pangram's AI-generated share of the front and the marker index of the front:
    rows (journal in lower case or 'all', period, value, lo, hi) by half-year, and each measure's level before the
    release (the estimate: the 2022 articles left out of the fit; Pangram: the articles online before the release; the index:
    the half-years up to the release pooled)."""
    hs = F.halves(a.cfg)
    out, base = {}, {}
    f = F.source(a.data, "data/estimate/llm_modified_share.csv")
    if f.exists():
        d = F.estimate_rows(pd.read_csv(f))
        d = d[(d.section == "front") & (d.family == "pooled") & (d.vocabulary == "all")]
        out["de"] = d[d.period.isin(hs)].rename(columns={"alpha_mle": "value", "lo_article": "lo", "hi_article": "hi"})
        b = d[(d.journal == F.pooled_journal(d)) & (d.period == "2022")]
        base["de"] = float(b.alpha_mle.iloc[0]) if len(b) == 1 else np.nan
        base["de_hi"] = float(b.hi_article.iloc[0]) if len(b) == 1 else np.nan
        # each journal's own value of 2022, so that the correlation reads each journal's shift above it
        y22 = d[d.period == "2022"]
        base["de_by_journal"] = dict(zip(y22.journal, y22.alpha_mle.astype(float)))
    try:
        w = PT.with_words(PT.windows(a))
        w = w[w.item == "front"]
    except PT.Skip:
        w = pd.DataFrame()
    if len(w):
        rows = []
        for (j, h), g in w.groupby([w.journal.str.lower(), "half"]):
            rows.append(dict(journal=j, period=h, value=ratio(g, "w_generated"), lo=np.nan, hi=np.nan))
        for h, g in w.groupby("half"):
            mid, lo, hi = PT.share(g, "w_generated", a, "results", h)
            rows.append(dict(journal="all", period=h, value=mid, lo=lo, hi=hi))
        out["pg"] = pd.DataFrame(rows)
        base["pg"] = ratio(w[w.before], "w_generated")
        base["pg_hi"] = PT.share(w[w.before], "w_generated", a, "results", "before")[2]
    f = F.path(a, "data/markers/rates.csv")
    if f.exists():
        r = pd.read_csv(f)
        r = r[(r.sign == "index") & (r.section == "front")]
        if len(r):
            out["index"] = r[r.period.isin(hs)].rename(columns={"rate": "value"})
            base["index"] = pooled_before(r[r.journal == "all"], [h for h in hs if h <= launch_half])
    return out, base


def half_words(h):
    return f"the {'first' if h.endswith('H1') else 'second'} half of {h[:4]}"


def results_text(a, c, launch_half):
    series, base = three_series(a, launch_half)
    after = [h for h in F.halves(a.cfg) if h > launch_half]
    # the first half-year after the release whose 95 percent interval lies wholly above the level before it
    for m, d in series.items():
        g = d[(d.journal == "all") & d.period.isin(after)].sort_values("period")
        hit = g[g.lo > base.get(m, np.nan)]
        if len(hit):
            c[f"res_first_half_{m}"] = half_words(hit.period.iloc[0])
        # the yearly rule applied to the half-years (the Opus reader's second read, row 19): the half-year's interval
        # lies wholly above the interval of the level before the release, where that level has one
        if f"{m}_hi" in base:
            strict = g[g.lo > base[f"{m}_hi"]]
            if len(strict):
                c[f"res_first_half_strict_{m}"] = half_words(strict.period.iloc[0])
    # Pearson correlations of the group values over the journal and half-year groups after the release that have
    # every measure of the pair
    codes = {code.lower() for code, *_ in F.journals(a.cfg)}
    cells = {m: d[d.journal.isin(codes) & d.period.isin(after)].set_index(["journal", "period"]).value.astype(float)
             for m, d in series.items()}
    # the estimate enters as each journal's shift above its own value of 2022: the
    # journals' values with no LLM text differ (JCR's is the highest), and Pangram's level before the release is near 0
    if "de" in cells and base.get("de_by_journal"):
        j22 = base["de_by_journal"]
        cells["de"] = cells["de"] - np.array([j22.get(j, np.nan) for j, _ in cells["de"].index])
    for x, y in (("de", "pg"), ("de", "index"), ("pg", "index")):
        if x in cells and y in cells:
            j = pd.concat([cells[x], cells[y]], axis=1, join="inner").dropna()
            if len(j) >= 3 and j.iloc[:, 0].std() > 0 and j.iloc[:, 1].std() > 0:
                c[f"res_corr_{x}_{y}"] = f"{j.iloc[:, 0].corr(j.iloc[:, 1]):.2f}"
                c[f"res_corr_{x}_{y}_n"] = len(j)


def main(argv=None):
    a = F.args(argv, __doc__)
    late, label, start = latest(a.cfg)
    launch_half = F.half_of(str(a.cfg["chatgpt_launch"]))
    kept = {}

    def cells(a):
        c = Cells(t2_latest_label=label, t2_latest_start=start)
        pangram(a, c, late)
        estimate(a, c, late)
        edited_scores(a, c)
        markers(a, c, late, launch_half)
        edited_markers(a, c)
        word_excess(a, c, late)
        disclosure(a, c, late)
        results_text(a, c, launch_half)
        # the number of articles, texts or paragraphs behind each row group and column, for the note under the table
        for (group, col), n in sorted(c.n.items()):
            c[f"t2_n_{group}_{col}"] = n
        kept["note"] = note(a, c, label)
        return dict(c)

    # each printed cell and the note: shares and counts of groups, no row names an article
    c = F.values(a, "results_numbers", cells)
    # the main text has no tables, so no note is written; every t2_* and res_* key stays
    F.write_numbers(a.out, "results_numbers", SCRIPT, dict(c))
    wa_g1(a, dict(c))
    print(f"results_numbers: {len(c)} cells written")
    return dict(c)


KINDS = [("orig", "As published"), ("proof", "Proofreading"), ("edit", "Language editing"),
         ("rewr", "Rewriting in the model's own words"), ("outl", "Writing from an outline")]


def wa_g1(a, c):
    """Table WA-G1 as printed: each kind of editing, with the values that the Results cite for it (the t2_* keys);
    the full table by model is results/tables/wa-g1.csv. Writes paper/tables/wa_G1.md and wa_G1.csv."""
    import web_appendix_tables as W

    def v(k):
        x = c.get(k, "")
        return "" if x is None else str(x)
    rows = [{"Kind of editing": label,
             "Paragraphs that Pangram scored": v(f"t2_n_pg_every_{col}"),
             "Pangram: words in AI-generated passages": v(f"t2_pg_gen_{col}"),
             "Pangram: paragraphs with an AI-generated passage": v(f"t2_pg_art_gen_{col}"),
             "Pangram: paragraphs with an AI-generated or AI-assisted passage": v(f"t2_pg_art_ai_{col}"),
             "Distributional estimate": v(f"t2_de_front_{col}")} for col, label in KINDS]
    t = pd.DataFrame(rows)
    note = (f"Percent, except the paragraphs that Pangram scored. Pangram's three shares are on the {v('t2_n_pg_orig')} "
            "paragraphs whose published version and every edited version Pangram scored, so that each row gives the "
            "same paragraphs; the column of paragraphs scored counts every paragraph of that kind that Pangram scored. "
            "Words in AI-generated passages: all words of the paragraphs pooled. A paragraph counts in the two columns "
            "of paragraphs when Pangram placed at least one passage of it in AI-generated (or AI-generated or "
            "AI-assisted) text. Distributional estimate: the estimate of Web Appendix D on the paragraphs of the "
            "abstract, introduction and conceptual background, "
            f"{v('t2_n_de_orig')} paragraphs as published. All models pooled; results/tables/wa-g1.csv in the data and "
            "code that accompany the article gives each model's values.")
    d = Path(a.out) / "paper" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    t.to_csv(d / "wa_G1.csv", index=False)
    (d / "wa_G1.md").write_text(W.markdown("WA-G1", "EACH MEASURE ON THE PARAGRAPHS BEFORE AND AFTER EDITING, BY "
                                                    "KIND OF EDITING", t, note), encoding="utf-8")


if __name__ == "__main__":
    main()
