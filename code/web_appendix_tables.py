"""The tables of the web appendix (STRUCTURE.md, section 2), each from the files that the study's steps write.

    python code/web_appendix_tables.py [--data <folder>] [--out <folder>] [--only WA-C1 WA-D1 ...]

Each table is written as <out>/paper/tables/wa_<id>.csv and wa_<id>.md (wa_B1.md for TABLE WA-B1, the name that
paper/build.py reads for the marker <!-- wa-table: B1 -->), the .md opening with its title in the form
"TABLE WA-C1: TITLE" for the Word build; Web Appendix E's small multiples are written as paper/figures/web_appendix_figure_e1.pdf
and .png. A table whose input does not exist yet is skipped, and the run prints which ones and why. Shares are in
percent, each with its 95% interval in brackets where the input gives one, and n is the number of articles.
"""
import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
from common import scored  # noqa: E402
from common import settings as S  # noqa: E402
ADAPTED_VERSION = F.ADAPTED_VERSION   # the chosen version, named once in code/figstyle.py

SECTION_NAMES = {"front": "Abstract, introduction and background", "abstract": "Abstract", "introduction": "Introduction",
                 "theory": "Conceptual background", "general_discussion": "General discussion", "all": "All parts",
                 "whole": "Whole article"}
FAMILY_NAMES = {"pooled": "Three families pooled", "chatgpt": "ChatGPT (OpenAI)", "claude": "Claude (Anthropic)",
                "gemini": "Gemini (Google)"}


import pangram_prevalence as P  # noqa: E402
import pangram_tables as PT  # noqa: E402
from pangram_tables import Skip  # noqa: E402,F401  a table whose input does not exist yet


# ---------------------------------------------------------------------------------------------------------------------
# reading and formatting

def read(a, rel, kind="csv"):
    f = F.path(a, rel) if rel in F.CUT_COLUMNS else F.source(a.data, rel)   # no value for a group of fewer than 5
    if not f.exists():
        raise Skip(f"{rel} does not exist yet")
    if kind == "jsonl":
        return [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
    return pd.read_csv(f, low_memory=False)


def pct(v, digits=1):
    return "" if v is None or pd.isna(v) else f"{v * 100:.{digits}f}"


def ci(mid, lo, hi, digits=1):
    if pd.isna(mid):
        return ""
    if pd.isna(lo) or pd.isna(hi):
        return pct(mid, digits)
    return f"{pct(mid, digits)} [{pct(lo, digits)}, {pct(hi, digits)}]"


def with_n(text, n):
    return text if pd.isna(n) or text == "" else f"{text} (n = {int(n):,})"


def census(a):
    return read(a, "data/census/census.csv")


def scored_census(a):
    c = census(a)
    keep = scored.articles(a.cfg, a.data / "data/census/census.csv")
    c = c[c.doi.str.replace("/", "_").str.lower().isin(keep)].copy()
    c["half"] = c.date_online.map(F.half_of)
    c["year"] = c.date_online.str[:4]
    return c


def before_launch(cfg, dates):
    """Online before the cut (config cut: every article of 2022 is before)."""
    return dates.astype(str).str[:10] < F.cut(cfg)


def pangram_items(a, sampled=True):
    """For each scored text of an article, the last line that Pangram's configured version wrote for it in
    items.jsonl, with the article's journal and date. With sampled=False, the journals scored only as a sample
    (JAMS and IJRM) are left out, so that pooled values cover the five main journals."""
    version = str(a.cfg.get("pangram", {}).get("version") or "4.1")
    rows = {}
    for r in read(a, "data/pangram/items.jsonl", "jsonl"):
        if (str(r.get("version")) == version and r.get("set", "articles") == "articles"
                and r.get("item") in PT.ITEMS):
            rows[r["key"]] = r
    keep = scored.articles(a.cfg, a.data / "data/census/census.csv")
    out = []
    drop = set() if sampled else F.sampled_journals(a.cfg)
    for r in rows.values():
        art = keep.get(str(r["paper"]).lower())
        if art and art["journal"].lower() not in drop:
            out.append(dict(r, journal=art["journal"].upper(), date_online=art["date_online"],
                            doi=art["doi"], half=F.half_of(art["date_online"]), year=art["date_online"][:4]))
    if not out:
        raise Skip("data/pangram/items.jsonl has no scored text of the configured version")
    return pd.DataFrame(out)


def pangram_summary(items):
    """For a set of texts: n, the share with any AI-generated window, with any AI-assisted window, and the mean
    fraction of words that Pangram labels AI-generated and AI-assisted."""
    return pd.Series({
        "Texts": len(items),
        "Any AI-generated passage (%)": pct((items.num_ai_segments.fillna(0) > 0).mean()),
        "Any AI-assisted passage (%)": pct((items.num_ai_assisted_segments.fillna(0) > 0).mean()),
        "Words AI-generated (mean %)": pct(items.fraction_ai.fillna(0).mean()),
        "Words AI-assisted (mean %)": pct(items.fraction_ai_assisted.fillna(0).mean()),
    })


def estimate_cell(r):
    if pd.isna(r.alpha_mle) and F.is_small(r.n_articles):
        return F.SMALL["n_articles"]
    return with_n(ci(r.alpha_mle, r.lo_article, r.hi_article), r.n_articles)


def characteristic_rows(a, name):
    d = read(a, "data/estimate/article_characteristics.csv")
    fc = F.fig_cfg(a.cfg)
    d = d[d.characteristic == name]
    for c, v in (("family", fc.get("family", "pooled")), ("vocabulary", fc.get("vocabulary", "all")),
                 ("journal", F.pooled_journal(d))):
        if c in d.columns:
            d = d[d[c] == v]
    if d.empty:
        raise Skip(f"article_characteristics.csv has no rows for {name} yet")
    return F.estimate_rows(d)


def by_group_table(d):
    d = d.assign(cell=d.apply(estimate_cell, axis=1), Section=d.section.map(SECTION_NAMES).fillna(d.section))
    t = d.pivot_table(index=["Section", "period"], columns="group", values="cell", aggfunc="first")
    first = ["All articles", "frequent", "not frequent", "more similar", "less similar", "shorter", "longer",
             "received before", "received after", "states use for writing", "none", "North America", "Europe",
             "East Asia", "other", "research article", "review or meta-analysis", "kept"]
    t = t[sorted(t.columns, key=lambda g: first.index(g) if g in first else len(first))]
    t.index.names = ["Section", "Period"]
    return t.reset_index()


# ---------------------------------------------------------------------------------------------------------------------
# the tables: each returns (title, DataFrame, note)

# the census's step names (results/census/flow.csv) in the words the paper uses
STEP_NAMES = {"Second DOIs of the same article, merged": "Duplicate records removed",
              "Online before the window": "Online before January 1, 2019",
              "Online after the window": "Online after December 1, 2026",
              "Items": "Records screened",
              "Not a journal item (an SSRN record listed under the journal)": "SSRN records listed under a journal",
              "Excluded: not a research item": "Excluded: not research",
              "Research items": "Research articles and reviews",
              "No main text in the corpus": "Full text not obtained",
              "Research items with the article held": "Full text obtained",
              "with an article PDF": "PDF of the article",
              "with the publisher's full-text XML and no PDF": "Publisher XML, no PDF"}
STEP_PREFIXES = [("Records found", "Records identified"), ("Items online", "Online"), ("  of which research article", "  of which research articles"),
                 ("  of which other", "  of which other content")]

CHECK_NAMES = {"passed": "Passed", "held": "Did not pass", "to_cut_again": "To be cut again", "absent": "No such section", "not_cut": "Not cut",
               "not_article": "PDF is not the article", "error": "Error", "not_checked": "Not checked"}


def census_table(a, rel, columns, title, note=""):
    """A table of the census's results (code/census_tables.py), its columns renamed and in the given order."""
    d = read(a, rel)
    missing = [c for c in columns if c not in d.columns]
    if missing:
        raise Skip(f"{rel} has no column {missing}")
    d = d[list(columns)].rename(columns=columns)
    return title, d, note


def american_dates(text):
    """Every ISO date in a text written as American readers write it: 2019-01-01 becomes January 1, 2019, with a
    comma after the year when the sentence goes on."""
    def one(m):
        d = S.as_date(m.group(1))
        return f"{d:%B} {d.day}, {d.year}" + ("," if m.group(2) else "")
    text = re.sub(r"\b(\d{4}-\d{2}-\d{2})\b(?=( \w)?)", one, str(text))
    # a date the census already wrote with a short month name (Jan 1, 2015) gets the whole name
    def full(m):
        d = pd.to_datetime(m.group(1), format="%b %d, %Y")
        return f"{d:%B} {d.day}, {d.year}" + ("," if m.group(2) else "")
    return re.sub(r"\b((?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2}, \d{4})\b,?(?=( \w)?)", full, text)


def wa_a1(a):
    names = {"stage": "Step"}
    names.update({j["code"].upper(): F.journal_label(j) for j in a.cfg["journals"]})
    names["All"] = "All"
    title, d, note = census_table(a, "results/census/flow.csv", names,
                                  "NUMBER OF RECORDS AND ARTICLES AT EACH STEP OF THE CENSUS, BY JOURNAL")

    def plain(s):
        s = str(s)
        if s.strip() in STEP_NAMES:
            return s[:len(s) - len(s.lstrip())] + STEP_NAMES[s.strip()]
        for old, new in STEP_PREFIXES:
            if s.startswith(old):
                return new + s[len(old):]
        return s
    d["Step"] = d["Step"].map(plain).map(american_dates)
    return title, d, note


def wa_a2(a):
    d = read(a, "results/census/research_by_journal_year.csv")
    d = d.rename(columns={"journal": "Journal"})
    start, end = (S.as_date(a.cfg["window"][k]) for k in ("start", "end"))
    return ("RESEARCH ARTICLES BY JOURNAL AND YEAR OF FIRST ONLINE PUBLICATION", d,
            f"Research articles and reviews online from {start:%B} {start.day}, {start.year}, to {end:%B} {end.day}, "
            f"{end.year}.")


def wa_a3(a):
    d = read(a, "results/census/pdfs.csv")
    need = ["journal", "research_items", "publisher", "publisher_xml", "author_or_repository_copy", "unclear",
            "other_full_text", "no_full_text"]
    if any(c not in d.columns for c in need):
        raise Skip("results/census/pdfs.csv lacks a column of " + ", ".join(need))
    d = d.assign(pub=d.publisher + d.publisher_xml, other=d.unclear + d.other_full_text)
    if (d[["pub", "author_or_repository_copy", "other", "no_full_text"]].sum(axis=1) != d.research_items).any():
        raise SystemExit("Table WA-A3: a journal's kinds of full text do not add up to its research articles")
    d = d[["journal", "research_items", "pub", "author_or_repository_copy", "other", "no_full_text"]].rename(
        columns={"journal": "Journal", "research_items": "Research articles", "pub": "Publisher's PDF or XML",
                 "author_or_repository_copy": "Repository or author copy", "other": "Other or unclear source",
                 "no_full_text": "No full text"})
    return ("RESEARCH ARTICLES BY THE KIND OF FULL TEXT OBTAINED, BY JOURNAL", d,
            "Articles. Publisher's PDF or XML: the publisher's PDF or, for IJRM, the publisher's full-text XML; a PDF "
            "obtained after the first pages were checked is counted by the source from which we obtained it. Other or "
            "unclear source: a PDF whose first page does not show who made it. No full text: the articles whose text "
            "we could not obtain. Each row adds up to its research articles.")


def wa_a4(a):
    return census_table(a, "results/census/dates_printed.csv",
                        {"journal": "Journal", "year": "Year", "research_items": "Research articles",
                         "prints_received": "Received or submitted", "prints_revised": "Revised",
                         "prints_accepted": "Accepted", "prints_online": "Online date printed in the article"},
                        "RESEARCH ARTICLES THAT PRINT EACH DATE, BY JOURNAL AND YEAR")


B1_JOURNALS = ["jcr", "jcp", "jmr", "jm", "mksc", "jams", "ijrm"]


def wa_b1(a):
    """Each journal of the census: the research articles whose full text we obtained, and the articles whose
    abstract, introduction and background, whose general discussion, and whose two parts passed the check against
    the PDF (the records of that check, as paper/numbers/checked_counts.json counts them)."""
    f = a.data / "paper/numbers/checked_counts.json"
    if not f.exists():
        raise Skip("paper/numbers/checked_counts.json does not exist yet")
    k = {key: v["value"] if isinstance(v, dict) else v for key, v in json.loads(f.read_text(encoding="utf-8")).items()}
    c = read(a, "data/census/census.csv")
    c = c[(c["in_window"].astype(str) == "True") & c["class"].isin(["research article", "review or meta-analysis"])]
    held = c[c["main_text_held"].astype(str) == "True"].journal.str.lower().value_counts()
    rows = []
    for j in B1_JOURNALS + ["all"]:
        s = "" if j == "all" else f"_{j}"
        rows.append({"Journal": "All" if j == "all" else j.upper(),
                     "Full text obtained": int(held.sum() if j == "all" else held.get(j, 0)),
                     "Abstract, introduction and background passed": int(k.get(f"checked_front{s}", 0)),
                     "General discussion passed": int(k.get(f"checked_general_discussion{s}", 0)),
                     "Both parts passed": int(k.get(f"checked_both{s}", 0))})
    t = pd.DataFrame(rows)
    nums = getattr(a, "nums", None)
    if nums is not None:
        nums["wa_b1_texts_passed"] = int(t.iloc[-1]["Abstract, introduction and background passed"]
                                         + t.iloc[-1]["General discussion passed"])
        nums["wa_b1_full_text"] = int(t.iloc[-1]["Full text obtained"])
    return ("ARTICLES WHOSE TEXTS PASSED THE CHECK AGAINST THE ARTICLE PDF, BY JOURNAL", t,
            "Articles. Each text was cut from the article and checked against the page images of its PDF; only "
            "texts that passed were scored. A text that did not pass is one whose PDF we obtained after the other "
            "texts were checked, or whose cut text did not match its PDF.")


def wa_c1(a):
    it = pangram_items(a)
    it = it[before_launch(a.cfg, it.date_online)]
    if it.empty:
        raise Skip("no Pangram result for an article online before ChatGPT's release")
    rows = []
    for (j, y, item), g in it.groupby(["journal", "year", "item"]):
        rows.append(pd.concat([pd.Series({"Journal": j, "Year": y, "Part": SECTION_NAMES.get(item, item)}),
                               pangram_summary(g)]))
    for item, g in it.groupby("item"):   # 'All' is the seven journals' scored texts
        rows.append(pd.concat([pd.Series({"Journal": "All", "Year": "All", "Part": SECTION_NAMES.get(item, item)}),
                               pangram_summary(g)]))
    return ("PANGRAM 4.1 ON ARTICLES ONLINE FROM 2019 TO 2022, BY JOURNAL AND YEAR", pd.DataFrame(rows),
            "No language model of the kind Pangram detects was available to the authors of these articles, so every "
            "passage labelled AI-generated or AI-assisted is a false positive. The rows for all journals cover every "
            "text that Pangram scored in the seven journals.")


def wa_c2(a):
    cut_offs = F.fig_cfg(a.cfg).get("wa_c3_cut_offs", [0.5, 0.7, 0.9, 0.95, 0.99])
    it = pangram_items(a)   # the seven journals' scored texts
    # only the windows of the text whose result is used (an earlier scoring of a changed text has another sha256)
    win = PT.windows(a)
    top = win.groupby("key").score.max()
    it = it.assign(top=it.key.map(top), before=before_launch(a.cfg, it.date_online))
    rows = []
    for c in cut_offs:
        for label, g in (("Online 2019 to 2022", it[it.before]), ("Online from 2023", it[~it.before])):
            rows.append({"Passage score of at least": c, "Articles": label, "Texts": len(g),
                         "Texts with such a passage (%)": pct((g.top >= c).mean()) if len(g) else ""})
    return ("TEXTS WITH A PASSAGE AT OR ABOVE EACH SCORE CUT-OFF, ONLINE FROM 2019 TO 2022 AND FROM 2023",
            pd.DataFrame(rows), "The score is Pangram's AI-assistance score of a passage; a text counts when its "
            "highest passage reaches the cut-off. Every text that Pangram scored in the seven journals.")




def wa_d1(a):
    d = read(a, "data/estimate/validation.csv")
    fc = F.fig_cfg(a.cfg)
    d = d[d.family == fc.get("family", "pooled")]
    d = d.assign(cell=d.apply(lambda r: ci(r.alpha_mle, r.lo_article, r.hi_article), axis=1),
                 Section=d.section.map(SECTION_NAMES).fillna(d.section),
                 known=(d.alpha_true * 100).round(1))
    t = d.pivot_table(index=["Section", "known"], columns="vocabulary", values="cell", aggfunc="first")
    t = t[[v for v in ("all", "adjectives", "adverbs", "verbs") if v in t.columns]]
    t.columns = [{"all": "Full vocabulary", "adjectives": "Adjectives", "adverbs": "Adverbs",
                  "verbs": "Verbs"}[c] for c in t.columns]
    t.index.names = ["Section", "Known share (%)"]
    n = d.groupby("section").n_sentences.max()
    return ("ESTIMATED AGAINST KNOWN SHARES OF MODEL SENTENCES, FOR EACH PART OF THE ARTICLE", t.reset_index(),
            "Estimated share in percent [95% interval]. Sentences per known share: "
            + "; ".join(f"{SECTION_NAMES.get(s, s)}, {int(v):,}" for s, v in n.items()) + ".")


# Table WA-D3: the reference paragraphs each model answered, kept and discarded (src/generate/check_generated.py)
GEN_DIR = "data/ai_data/liang"
GEN_ITEMS = "data/human_data/model-side.jsonl"
GEN_COMMON = "data/human_data/model-side-7-common.json"
REASONS = [("failed", "No answer"), ("helper", "A second model in the call"), ("truncated", "Stopped at its length limit"),
           ("refusal", "Refused"), ("list", "Mostly a list"), ("length", "Length far from the original's"),
           ("copied", "Copied the original"), ("english", "Not in English")]   # the note lowers only the first letter


def model_label(mid):
    """The model's name as the text gives it: GPT-4o, Claude Opus 4.5, Gemini 4 Neon."""
    base = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", re.sub(r"\s*\(.*\)$", "", mid))
    if base.lower().startswith("gpt-"):
        return "GPT-" + base[4:]
    if base.lower().startswith("claude-"):
        parts = base.split("-")[1:]
        words = [p for p in parts if not p.isdigit()]
        nums = [p for p in parts if p.isdigit()]
        return "Claude " + " ".join(w.capitalize() for w in words) + (" " + ".".join(nums) if nums else "")
    return base


def gen_paragraphs(a, items, answered):
    """The paragraphs the table counts: every reference paragraph once each model has answered all of them, otherwise
    the paragraphs of the interim reference (the five journals' paragraphs and the JAMS and IJRM paragraphs that every
    model answered, data/human_data/model-side-7-common.json)."""
    every = set(items)
    if all(every <= ids for ids in answered.values()):
        return every, "every reference paragraph"
    f = a.data / GEN_COMMON
    if not f.exists():
        return every, "every reference paragraph"
    common = set(json.loads(f.read_text(encoding="utf-8"))["ids"])
    keep = {i for i, it in items.items() if it["journal"] not in ("jams", "ijrm")} | (common & every)
    return keep, ("the reference paragraphs of JCR, JCP, JMR, JM and Marketing Science and the JAMS and IJRM "
                  "paragraphs that every model answered")


# the short names of the models in the keys of Web Appendix D.3 (wad3_kept_<slug>_n)
MODEL_SLUGS = {"gpt-4o-2024-08-06": "gpt4o", "gpt-4.1-2025-04-14": "gpt41", "gpt-5-2025-08-07": "gpt5",
               "claude-opus-4-5": "opus45", "claude-sonnet-4-6": "sonnet46", "claude-sonnet-5-5": "sonnet55",
               "Gemini 4 Neon (Low)": "neon", "Gemini 4 Hydrogen (Low)": "hydrogen"}


def wad3_keys(a, kept, why, sent):
    """The keys of the text of Web Appendix D.3: the answers each model kept (wad3_kept_<slug>_n), the paragraphs given
    to each (wad3_sent_n, the same for every model), the fewest and the most kept among the models other than GPT-5
    (wad3_kept_other_min_n, wad3_kept_max_n), and GPT-5's answers discarded as mostly a list (wad3_list_gpt5_n). The
    text says that GPT-5 kept the fewest and that a list was its main reason for discarding, so both are checked."""
    if len(set(sent.values())) != 1:
        raise SystemExit(f"wad3_keys: the models were given different numbers of paragraphs: {sent}")
    g5 = next(m for m in kept if MODEL_SLUGS[m] == "gpt5")
    if kept[g5] != min(kept.values()) or sum(v == kept[g5] for v in kept.values()) != 1:
        raise SystemExit(f"wad3_keys: GPT-5 did not keep the fewest answers alone: {kept}")
    if why[g5]["list"] != max(why[g5].values()):
        raise SystemExit(f"wad3_keys: 'mostly a list' is not GPT-5's largest reason for discarding: {why[g5]}")
    for m, n in kept.items():
        a.nums[f"wad3_kept_{MODEL_SLUGS[m]}_n"] = n
    others = [n for m, n in kept.items() if m != g5]
    a.nums.update({"wad3_sent_n": next(iter(sent.values())), "wad3_kept_other_min_n": min(others),
                   "wad3_kept_max_n": max(kept.values()), "wad3_list_gpt5_n": why[g5]["list"]})


def wa_d3_models(a):
    """By model: the reference paragraphs sent, the answers kept and discarded (by the first reason that discards
    them), and the median length in words of the originals and of the kept answers."""
    sys.path.insert(0, str(F.ROOT / "src" / "generate"))
    import check_generated as CG
    f_items = a.data / GEN_ITEMS
    if not f_items.exists():
        raise Skip(f"{GEN_ITEMS} does not exist yet")
    items = {it["id"]: it for it in (json.loads(x) for x in open(f_items, encoding="utf-8") if x.strip())}
    sha = {i: hashlib.sha256(it["text"].encode("utf-8")).hexdigest() for i, it in items.items()}
    models = [m["id"] for m in (a.cfg.get("model_text") or {}).get("models", [])]
    if not models:
        raise Skip("config/study.yaml lists no models")
    latest = {}
    for m in models:
        f = a.data / GEN_DIR / f"{re.sub(r'[^0-9A-Za-z.-]', '_', m).strip('_')}.jsonl"
        if not f.exists():
            raise Skip(f"{f.name} does not exist yet")
        last = {}
        for x in open(f, encoding="utf-8"):
            if not x.strip():
                continue
            r = json.loads(x)
            if r.get("id") not in items or r.get("input_sha256") != sha[r["id"]]:
                continue   # an answer to a paragraph that has since changed is not counted
            if r["id"] not in last or r.get("output"):
                last[r["id"]] = r
        latest[m] = last
    answered = {m: {i for i, r in last.items() if r.get("output")} for m, last in latest.items()}
    keep_ids, which = gen_paragraphs(a, items, answered)
    rows, reasons_all = [], {k: 0 for k, _ in REASONS}
    kept_by, why_by, sent_by = {}, {}, {}
    for m in models:
        sent = kept = 0
        why = {k: 0 for k, _ in REASONS}
        w_in, w_out = [], []
        for i in sorted(keep_ids):
            r = latest[m].get(i)
            if r is None:
                continue
            sent += 1
            r = dict(r)
            r.setdefault("task", "liang")
            fl = CG.flags(r, items[i]["text"])
            first = next((k for k, _ in REASONS if k in fl), None)
            if first:
                why[first] += 1
                reasons_all[first] += 1
            else:
                kept += 1
                w_in.append(len(CG.words(items[i]["text"])))
                w_out.append(len(CG.words(CG.clean(r["output"])[0])))
        row = {"Model": model_label(m), "Paragraphs sent": sent, "Answers kept": kept,
               "Answers discarded": sent - kept,
               "Median words, original": int(np.median(w_in)) if w_in else "",
               "Median words, answer": int(np.median(w_out)) if w_out else ""}
        row.update({label: why[k] for k, label in REASONS})
        rows.append(row)
        kept_by[m], why_by[m], sent_by[m] = kept, why, sent
    if set(kept_by) == set(MODEL_SLUGS):   # the paper's eight models; otherwise no key, and the build refuses the text
        wad3_keys(a, kept_by, why_by, sent_by)
    t = pd.DataFrame(rows)
    low = {k: label[0].lower() + label[1:] for k, label in REASONS}
    named = [f"{low[k]}, {reasons_all[k]:,}" for k, _ in REASONS if reasons_all[k]]
    note = (f"We counted {which}, with one answer for each model and paragraph: the last answer written for the "
            "paragraph's current text. We discarded an answer for the first of these reasons that applied: "
            + ", ".join(low[k] for k, _ in REASONS) + ". "
            + ("Answers discarded, all models: " + "; ".join(named) + "." if named else "We discarded no answer.")
            + " The median lengths are of the kept answers and of the paragraphs that they answered.")
    return "THE ANSWERS OF EACH MODEL", t, note


# the estimate of Liang et al. (2025) with the changes A to E added one at a time, and A to D without C, in the order
# of the table (paper/numbers/estimate_variants.json, ev_<code>_*)
VARIANTS = [(c, label + (" (our estimate)" if c == ADAPTED_VERSION else "")) for c, label in
            [("original", "None (Liang et al., 2025)"), ("a", "A"), ("ab", "A and B"), ("abc", "A to C"),
             ("abcd", "A to D"), ("abcde", "A to E"), ("abd", "A, B and D (without C)")]]
EV_FILE = "paper/numbers/estimate_variants.json"


def ev_keys(a):
    f = a.data / EV_FILE
    if not f.exists():
        raise Skip(f"{EV_FILE} does not exist yet")
    return {k: (v.get("value") if isinstance(v, dict) else v) for k, v in
            json.loads(f.read_text(encoding="utf-8")).items()}


def wa_d3(a):
    """What each change contributes: the estimate with each set of changes on the articles of 2021, outside the fit,
    on mixes of known shares and on the edited paragraphs."""
    ev = ev_keys(a)

    def v(k):
        return ev.get(k, "")

    def two(x):
        return f"{float(x):.2f}" if x not in (None, "") else ""
    rows = []
    for code, label in VARIANTS:
        p = f"ev_{code}_"
        rows.append({"Changes": label,
                     "Root mean square in 2021 (percent)": v(p + "rms2021_pct"),
                     "Mean error on known mixes (points)": v(p + "mix_error_pts"),
                     "Slope on known mixes": two(v(p + "mix_slope")),
                     "Edited paragraphs as published (percent)": v(p + "edited_orig_pct"),
                     "Proofreading minus published (points)": v(p + "edited_proof_pts"),
                     "Language editing minus published (points)": v(p + "edited_edit_pts"),
                     "Rewriting minus published (points)": v(p + "edited_rewr_pts"),
                     "Writing from an outline minus published (points)": v(p + "edited_outl_pts"),
                     "Correlation with Pangram": two(v(p + "pangram_r_raw"))})
    note = (f"A: a separate fit for each part of the article. B: citations and statistics removed from the human and "
            f"the LLM texts. C: each journal's own human word rates, drawn toward the rates of all journals, with one "
            f"LLM shift per word. D: rescaling on articles outside the fit. E: each journal's own LLM shift per word, "
            f"drawn toward the shift of all journals by one amount per part, set by the likelihood of LLM texts left "
            f"out of the fit. Each row adds its changes to the estimate of Liang et al. (2025); the last row is A to D "
            f"without C. We fitted each row on the articles of {v('ev_fit_start_year')} to {v('ev_fit_end_year')} "
            f"and tested it on the articles of {v('ev_select_year')}, with {v('ev_boot')} bootstrap samples. Root "
            f"mean square in {v('ev_select_year')}: over the seven journals, of the estimate for articles written "
            f"before ChatGPT's release, whose true share is zero. Known mixes: each "
            f"journal's human sentences of {v('ev_select_year')}, from articles that gave no paragraph to the LLM "
            "texts, mixed at known shares with LLM sentences written from other paragraphs of 2021 and 2022, the "
            "journal's own where it has enough and otherwise those of all journals. Edited paragraphs: each column of "
            "a kind of editing is a difference from the published paragraphs, in points: the estimate after that "
            "kind of editing minus the estimate for the same paragraphs as published.")
    return "WHAT EACH CHANGE TO THE ESTIMATE CONTRIBUTES", pd.DataFrame(rows), note


def wa_d4_journals(a):
    """Each journal's estimate in 2021 and 2022, the estimate of Liang and colleagues against ours."""
    ev = ev_keys(a)
    names = {j["code"].lower(): F.journal_label(j) for j in a.cfg["journals"]}
    order = [j["code"].lower() for j in a.cfg["journals"]] + ["all"]

    def cell(code, y, j):
        p = f"ev_{code}_{y}_{j}"
        mid = ev.get(p + "_pct")
        if mid is None or mid == "":
            return ""
        lo, hi = ev.get(p + "_lo_pct"), ev.get(p + "_hi_pct")
        return f"{mid} [{lo}, {hi}]" if lo not in (None, "") and hi not in (None, "") else f"{mid}"

    def rbar(code, y, j):
        p = f"ev_{code}_{y}_{j}_rbar"
        mid, lo, hi = ev.get(p), ev.get(p + "_lo"), ev.get(p + "_hi")
        if mid in (None, ""):
            return ""
        return f"{mid} [{lo}, {hi}]" if lo not in (None, "") and hi not in (None, "") else f"{mid}"
    rows = [{"Journal": names.get(j, "The seven journals together"),
             "Liang et al. (2025), 2021": cell("original", "2021", j),
             "Liang et al. (2025), 2022": cell("original", "2022", j),
             "Adapted, 2021": cell(ADAPTED_VERSION, "2021", j),
             "Adapted, 2022": cell(ADAPTED_VERSION, "2022", j)} for j in order]
    t = pd.DataFrame(rows)
    rb = []
    for y in ("2021", "2022"):
        col = [rbar(ADAPTED_VERSION, y, j) for j in order]
        if any(col):
            t[f"Adapted, {y}, mean likelihood ratio minus 1"] = col
            rb += col
    note = ("The distributional estimate, in percent, for the abstract, introduction and conceptual background of "
            "articles online in each year, all written before ChatGPT's release; the 2022 values with "
            "their 95% interval from bootstrap samples of articles.")
    if any(rb):
        note += (" The mean likelihood ratio minus 1 is, for our estimate, the mean over the sentences of the "
                 "likelihood ratio of the LLM texts to the human texts, minus 1, with its 95% interval. For sentences "
                 "drawn from the human texts it is 0 on average; it can fall below 0, which the estimate, bounded "
                 "at zero, cannot show.")
    return ("EACH JOURNAL'S ESTIMATE ON ARTICLES WRITTEN BEFORE CHATGPT'S RELEASE, LIANG ET AL. (2025) AND OURS", t,
            note)


def wa_d4(a):
    d = read(a, "data/estimate/llm_modified_share.csv")
    d = d[(d.journal == F.pooled_journal(d)) & (d.vocabulary == F.fig_cfg(a.cfg).get("vocabulary", "all"))]
    d = F.estimate_rows(d)
    hs = F.halves(a.cfg) + ["after", "2022"]
    d = d[d.period.isin(hs)]
    d = d.assign(cell=d.apply(lambda r: ci(r.alpha_mle, r.lo_article, r.hi_article), axis=1),
                 Section=d.section.map(SECTION_NAMES).fillna(d.section),
                 order=d.period.map({h: i for i, h in enumerate(hs)}))
    t = d.pivot_table(index=["Section", "order", "period"], columns="family", values="cell", aggfunc="first")
    t = t[[f for f in ("pooled", "chatgpt", "claude", "gemini") if f in t.columns]]
    t.columns = [FAMILY_NAMES[c] for c in t.columns]
    t = t.reset_index().drop(columns="order").rename(columns={"period": "Period"})
    t["Period"] = t.Period.replace({"after": "Online from 2023",
                                    "2022": "2022"})
    return ("THE ESTIMATE WITH THE MODEL TEXT OF EACH FAMILY OF LANGUAGE MODELS, ALL JOURNALS", t,
            "The distributional estimate, in percent [95% interval].")


SIGN_WORDS = {
    # sources
    "published_paper": "published paper", "wikipedia": "Wikipedia's Signs of AI writing", "humanizer": "the humanizer",
    "public_practice": "public practice", "proposed_by_us": "proposed by us", "prose_lint": "our prose checker",
    "earlier_detector_tests": "our earlier detector tests", "control": "control",
    # kinds and directions
    "grammatical_feature": "grammatical feature", "sentence_form": "sentence form", "paragraph_form": "paragraph form",
    "models_more": "more", "models_less": "less", "two_sided": "either way",
}
TIER_WORDS = {"uncounted_pattern": "not yet counted", "parser": "the grammar parser", "model": "a language model",
              "wordlist": "a word list", "external": "another tool", "pattern": "a pattern",
              "statistic": "a statistic"}
UNCOUNTED = {"uncounted_pattern": "not counted yet", "parser": "not counted yet (it needs the grammar parser)",
             "model": "not counted yet (it needs a language model)"}


def sign_words(v, words=SIGN_WORDS):
    """A cell of the markers' file in words: each part of a list ('published_paper; wikipedia') by the given words."""
    if pd.isna(v):
        return ""
    return "; ".join(words.get(p.strip(), p.strip().replace("_", " ")) for p in str(v).split(";"))


def tier_words(v):
    return sign_words(v, TIER_WORDS)


def reason_words(v):
    """The reason a marker was kept or dropped, in one pass so that no replaced word is replaced again: the tier of a
    marker not counted, the sample file, and other markers' codes ('a part of em_dash') by their names."""
    if pd.isna(v):
        return ""

    def one(m):
        if m.group(1):
            return UNCOUNTED.get(m.group(1), "not counted yet")
        if m.group(2):
            return "a sample of paragraphs"
        s = m.group(3).replace("_", " ")
        return s
    return re.sub(r"not counted \(tier (\w+)\)|(paragraph_forms\.csv)|([A-Za-z]+(?:_[A-Za-z]+)+)", one, str(v))


def wa_e1(a):
    d = read(a, "data/markers/signs_tested.csv")
    labels = F.sign_labels(d)
    yes = lambda v: "Yes" if str(v).strip().lower() in ("true", "1", "yes") else "No"  # noqa: E731
    num = lambda v, k=2: "" if pd.isna(v) else f"{float(v):.{k}f}"  # noqa: E731
    cols = {"Marker": d.sign.map(labels)}
    for src, name, f in (
            ("category", "Kind", sign_words), ("origin", "Source", sign_words),
            ("direction", "Models use it", sign_words), ("tier", "Counted by", tier_words),
            ("precision_pct", "Matches judged correct (%)", lambda v: num(v, 0)),
            ("part1_trend_per_year", "Trend before the release, per year", num),
            ("part1_trend_p", "p", num),
            ("part2_effect", "Model text minus original, per 1,000 words", num)):
        if src in d.columns:
            cols[name] = d[src].map(f)
    if {"part2_lo", "part2_hi"} <= set(d.columns):
        cols["Interval"] = [f"[{num(lo)}, {num(hi)}]" if pd.notna(lo) else "" for lo, hi in zip(d.part2_lo, d.part2_hi)]
    if "part2_ratio" in d.columns:
        cols["Model rate over original rate"] = d.part2_ratio.map(num)
    if "precision" in d.columns and "precision_pct" not in d.columns:
        cols["Matches judged correct (%)"] = d.precision.map(lambda v: num(float(v) * 100 if float(v) <= 1 else v, 0))
    cols["Kept"] = d.kept.map(yes)
    why = "why" if "why" in d.columns else ("reason" if "reason" in d.columns else None)
    if why:
        cols["Reason"] = d[why].map(reason_words)
    t = pd.DataFrame(cols)
    t = t.sort_values("Kept", ascending=False, kind="stable")
    return ("THE LINGUISTIC MARKERS, THEIR SOURCES AND THE RESULT OF EACH TEST", t,
            "Every marker we considered, with where it comes from, whether models use it more or less than authors, "
            "and the result of the tests that decide whether it enters the marker index. For each paragraph that a "
            "model rewrote, we subtract the marker's rate per 1,000 words in the paragraph as published from its "
            "rate in the model's text (for a statistic such as sentence length, the difference of the two values), "
            "and we average these differences over the paragraphs, with a 95% interval. The last number "
            "column divides the models' pooled rate by the pooled rate in the paragraphs as published.")


LEVELS = [("words_generated", "Words labeled as AI-generated"),
          ("words_assisted", "Words labeled as AI-assisted"),
          ("sentences_generated", "Sentences labeled as AI-generated"),
          ("sentences_assisted", "Sentences labeled as AI-assisted"),
          ("paragraphs_any_generated", "Paragraphs with an AI-generated sentence"),
          ("paragraphs_mostly_generated", "Paragraphs with mostly AI-generated sentences"),
          ("articles_any_generated", "Articles with an AI-generated passage"),
          ("articles_any_ai", "Articles with an AI-generated or AI-assisted passage")]


def census_cell(x):
    """A Pangram share of the census: its interval only while some stratum of the row is incomplete."""
    inc = int(x.incomplete_strata.iloc[0]) if "incomplete_strata" in x.columns and pd.notna(
        x.incomplete_strata.iloc[0]) else 0
    return ci(x.value.iloc[0], x.lo.iloc[0], x.hi.iloc[0]) if inc else pct(x.value.iloc[0])


CENSUS_NOTE = ("Percent; the census's share estimated from the articles that Pangram scored, each journal and half-year "
               "weighted by its number of articles. Where Pangram did not score every article of a row, the 95 "
               "percent interval in brackets, with the finite-population correction, covers the articles it did not "
               "score, treated as if drawn at random from their journal and half-year. For JAMS and IJRM, Pangram "
               "scored a random subset of each half-year; for {partial}, the articles that it did not score are "
               "those whose full text we obtained or checked against the PDF after Pangram had scored the other "
               "articles. A value without an interval is exact.")


def census_note(prev):
    """CENSUS_NOTE with the journals other than JAMS and IJRM in which Pangram did not score every article of some
    period, read from results/pangram/prevalence.csv."""
    names = {"jcr": "JCR", "jcp": "JCP", "jmr": "JMR", "jm": "JM", "mksc": "Marketing Science"}
    j = prev.journal.astype(str).str.lower()
    part = set(j[(prev.n_articles < prev.n_census) & j.isin(list(names))])
    got = [v for k, v in names.items() if k in part]
    if not got:
        head, tail = CENSUS_NOTE.split("; for {partial}")
        return head + "." + tail.split("other articles.", 1)[1]
    return CENSUS_NOTE.format(partial=got[0] if len(got) == 1 else ", ".join(got[:-1]) + " and " + got[-1])


def wa_c7(a):
    """Pangram at every level, by period, for the seven journals pooled: words and articles from
    results/pangram/prevalence.csv, sentences and paragraphs from results/pangram/levels.csv (journal 'all')."""
    prev = P.require_census(read(a, "results/pangram/prevalence.csv"))
    note0 = census_note(prev)
    prev = prev[prev.journal == "all"]
    try:
        lev = read(a, "results/pangram/levels.csv")
        lev = lev[lev.journal == "all"] if "journal" in lev.columns else lev
    except Skip:
        lev = pd.DataFrame(columns=["period", "measure", "value", "lo", "hi", "n_articles"])
    cols = ["period", "measure", "value", "lo", "hi", "n_articles", "n_census", "incomplete_strata"]
    d = pd.concat([prev.reindex(columns=cols), lev.reindex(columns=cols).assign(levels=True)])
    order = ["before"] + sorted(p for p in d.period.astype(str).unique() if p not in ("before", "after")) + ["after"]
    names = {"before": "Online 2019 to 2022", "after": "Online from 2023 (pooled)"}
    rows = []
    for p in order:
        g = d[d.period.astype(str) == p]
        if g.empty:
            continue
        r = {"Period": names.get(p, p)}
        n_prev = g[g.levels.isna()].n_articles if "levels" in g else g.n_articles
        n_lev = g[g.levels.notna()].n_articles if "levels" in g else pd.Series(dtype=float)
        census = g[g.levels.isna()].n_census if "levels" in g else g.n_census
        r["Articles in the census"] = int(census.max()) if len(census) and pd.notna(census.max()) else ""
        r["Articles scored"] = int(n_prev.max()) if len(n_prev) else ""
        r["Articles scored, sentences and paragraphs"] = int(n_lev.max()) if len(n_lev) else ""
        for m, name in LEVELS:
            x = g[g.measure == m]
            r[name] = census_cell(x) if len(x) else ""
        rows.append(r)
    if not rows:
        raise Skip("no Pangram level has been computed yet")
    return ("PANGRAM 4.1 AT THE LEVEL OF WORDS, SENTENCES, PARAGRAPHS AND ARTICLES, BY PERIOD", pd.DataFrame(rows),
            note0 + " A sentence takes the label of the passage that contains its middle character; a paragraph is "
            "the text between two line breaks of the text that Pangram scored. Every level covers the seven "
            "journals; Table WA-C8 gives each journal. Each year is the year of first online publication, "
            "from 2023.")


C8_MEASURES = [("articles_any_generated", "Articles with an AI-generated passage"),
               ("articles_any_ai", "Articles with an AI-generated or AI-assisted passage"),
               ("words_generated", "Words labeled as AI-generated"),
               ("words_assisted", "Words labeled as AI-assisted")]


def wa_c8(a):
    """Pangram for each of the seven journals, before and after ChatGPT's release, from the journal rows of
    results/pangram/prevalence.csv: the census's share estimated from the scored articles."""
    prev = P.require_census(read(a, "results/pangram/prevalence.csv"))
    note0 = census_note(prev)
    codes = [(c.lower(), name) for c, name, *_ in F.journals(a.cfg)]
    prev = prev[prev.journal.astype(str).str.lower().isin([c for c, _ in codes])
                & prev.period.astype(str).isin(["before", "after"])]
    if prev.empty:
        raise Skip("results/pangram/prevalence.csv has no journal row")
    names = {"before": "Online 2019 to 2022", "after": "Online from 2023"}
    rows = []
    for j, name in codes:
        for p in ("before", "after"):
            g = prev[(prev.journal.astype(str).str.lower() == j) & (prev.period.astype(str) == p)]
            if g.empty:
                continue
            r = {"Journal": name, "Period": names[p],
                 "Articles in the census": int(g.n_census.max()) if "n_census" in g else "",
                 "Articles scored": int(g.n_articles.max())}
            for m, label in C8_MEASURES:
                x = g[g.measure == m]
                r[label] = census_cell(x) if len(x) else ""
            rows.append(r)
    seed = ((a.cfg.get("pangram") or {}).get("after_main") or {}).get("seed")
    return ("PANGRAM 4.1 IN EACH JOURNAL, ONLINE FROM 2019 TO 2022 AND FROM 2023", pd.DataFrame(rows),
            note0 + " The subset of JAMS and IJRM was drawn at random"
            + (f" (seed {seed})" if seed is not None else "") + " in equal turns from each journal and half-year.")


def wa_f1(a):
    d = F.edited_main(read(a, "data/edited/scores.csv"), by_model=True)
    if "model" not in d.columns:
        d = d.assign(model="all")
    d = d.assign(cell=d.apply(lambda r: F.SMALL["n_paragraphs"] if pd.isna(r.value) and F.is_small(
        r.get("n_paragraphs")) else ci(r.value, r.lo, r.hi), axis=1))
    t = d.pivot_table(index=["measure", "condition"], columns="model", values="cell", aggfunc="first")
    t.index.names = ["Measure", "Editing"]
    return ("EACH MEASURE ON THE ORIGINAL AND THE EDITED PARAGRAPHS, BY EDITING PROMPT AND LANGUAGE MODEL",
            t.reset_index(), "Share or index in percent [95% interval].")


def wa_g(a, name, title):
    return (title, by_group_table(characteristic_rows(a, name)),
            "The distributional estimate, in percent [95% interval] (n = articles).")


ESTIMATE_NOTE = "The distributional estimate, in percent [95% interval] (n = articles)."


def wa_h(a):
    d = characteristic_rows(a, "jcp_received")
    # keys for the Results: the front's estimate of each group in 2023, 2024 and after the
    # release, with its interval and its articles: wa_h_<before|after>_<period>_pct, _lo_pct, _hi_pct, _n
    nums = getattr(a, "nums", None)
    if nums is not None:
        for _, r in d[(d.section == "front") & d.period.isin(["2023", "2024", "after"])].iterrows():
            g = "before" if str(r.group).endswith("before") else "after"
            p = "after" if r.period == "after" else r.period
            stem = f"wa_h_{g}_{p}"
            nums[f"{stem}_pct"] = round(float(r.alpha_mle) * 100, 1)
            nums[f"{stem}_lo_pct"] = round(float(r.lo_article) * 100, 1)
            nums[f"{stem}_hi_pct"] = round(float(r.hi_article) * 100, 1)
            nums[f"{stem}_n"] = int(r.n_articles)
    return ("JCP ARTICLES RECEIVED BEFORE AND AFTER THE RELEASE OF CHATGPT, AMONG THOSE ONLINE FROM 2023",
            by_group_table(d),
            ESTIMATE_NOTE + " Articles of the Journal of Consumer Psychology online from 2023 that print a "
            "received date, by whether they were received before or after November 30, 2022, the day of ChatGPT's release.")


def wa_i1(a):
    c = scored_census(a)
    if "ai_statement_kind" not in c.columns:
        raise Skip("the census has no column ai_statement_kind")
    kinds = c.ai_statement_kind.fillna("not read")
    t = pd.crosstab([c.journal.str.upper(), c.year], kinds)
    order = ["writing", "translation", "research method or materials", "not a statement of use", "none found",
             "not read"]
    t = t[[k for k in order if k in t.columns] + [k for k in t.columns if k not in order]]
    t.columns = [str(k)[:1].upper() + str(k)[1:] for k in t.columns]
    t.index.names = ["Journal", "Year"]
    return ("ARTICLES BY THE KIND OF AI-USE STATEMENT THEY PRINT, BY JOURNAL AND YEAR", t.reset_index(),
            "Each article is counted once, under the first of these kinds that its text states: use for writing or "
            "editing (Writing), use for translating text, study materials or data (Translation), and use in the "
            "research itself (Research method or materials). No statement of use counts the articles whose whole "
            "text was searched with no statement, among them those whose text names AI without declaring its use. "
            "Not read counts the articles whose file we did not have when we searched for statements.")


def wa_i2(a):
    return ("THE ESTIMATE FOR ARTICLES THAT STATE THE USE OF AI FOR WRITING AND FOR THE OTHERS",
            by_group_table(characteristic_rows(a, "ai_statement")), ESTIMATE_NOTE)


def wa_j(a, name, title, without, group="kept", note=""):
    """J.1, J.2 and J.6: the estimate on all articles beside the estimate on one group of them (the articles kept,
    or each section's first 255 words)."""
    kept = characteristic_rows(a, name)
    kept = kept[kept.group == group]
    if kept.empty:
        raise Skip(f"article_characteristics.csv has no kept rows for {name} yet")
    d = read(a, "data/estimate/llm_modified_share.csv")
    fc = F.fig_cfg(a.cfg)
    # all articles of the same journals as the group's rows ('five' once the characteristics have it, else 'all')
    journal = str(kept.journal.iloc[0]) if "journal" in kept.columns else "all"
    d = F.estimate_rows(d[(d.family == fc.get("family", "pooled")) & (d.vocabulary == fc.get("vocabulary", "all"))
                          & (d.journal == journal)])
    both = pd.concat([d.assign(group="All articles"), kept.assign(group=without)])
    both = both[both.period.isin(set(kept.period)) & both.section.isin(set(kept.section))]
    return (title, by_group_table(both)[["Section", "Period", "All articles", without]], ESTIMATE_NOTE + note)


def period_order(p):
    """2019Q1 ... 2026Q4, then the years 2022 ... 2026, in time order within each kind."""
    p = str(p)
    return (0 if "Q" in p else 1, p)


def wa_j3(a):
    d = read(a, "data/estimate/llm_modified_share.csv")
    fc = F.fig_cfg(a.cfg)
    d = d[(d.family == fc.get("family", "pooled")) & (d.vocabulary == fc.get("vocabulary", "all"))]
    d = d[d.period.astype(str).str.fullmatch(r"\d{4}(Q[1-4])?")]
    d = d[d.journal == F.pooled_journal(d)]   # the seven journals, every checked article
    if d.empty:
        raise Skip("llm_modified_share.csv has no quarters or years yet")
    d = F.estimate_rows(d)
    d = d.assign(cell=d.apply(estimate_cell, axis=1), Section=d.section.map(SECTION_NAMES).fillna(d.section),
                 order=d.period.map(period_order))
    t = d.sort_values("order").pivot_table(index="period", columns="Section", values="cell", aggfunc="first",
                                           sort=False)
    t = t.loc[sorted(t.index, key=period_order)]
    t.index.name = "Period"
    return ("THE ESTIMATE BY QUARTER AND BY YEAR, ALL JOURNALS", t.reset_index(), ESTIMATE_NOTE)


def wa_j4(a):
    d = read(a, "data/estimate/llm_modified_share.csv")
    fc = F.fig_cfg(a.cfg)
    d = d[(d.family == fc.get("family", "pooled")) & (d.vocabulary == fc.get("vocabulary", "all"))
          & (d.journal != "all")]
    d = F.estimate_rows(d)
    hs = F.halves(a.cfg) + ["after"]
    d = d[d.period.isin(hs)]
    d = d.assign(cell=d.apply(estimate_cell, axis=1), Section=d.section.map(SECTION_NAMES).fillna(d.section),
                 order=d.period.map({h: i for i, h in enumerate(hs)}), j=d.journal.str.upper())
    t = d.pivot_table(index=["Section", "order", "period"], columns="j", values="cell", aggfunc="first")
    t = t[[c for c, *_ in [(j["code"].upper(),) for j in a.cfg["journals"]] if c in t.columns]]
    t = t.reset_index().drop(columns="order").rename(columns={"period": "Period"})
    t["Period"] = t.Period.replace({"after": "Online from 2023"})
    return ("THE ESTIMATE BY JOURNAL", t,
            "The distributional estimate, in percent [95% interval] (n = articles).")


DETECTOR_NAMES = {"binoculars": "Binoculars", "fast_detectgpt": "Fast-DetectGPT", "desklib": "Desklib",
                  "gpttrace": "GPTTrace", "radar": "RADAR", "tmr": "TMR", "fakespot": "Fakespot",
                  "superannotate": "SuperAnnotate", "hc3": "HC3 ChatGPT detector",
                  "openai_gpt2": "OpenAI GPT-2 output detector", "econ_ai_detector": "Goldsmith-Pinkham's detector"}
EDITED_NAMES = {"original": "Paragraphs as published", "proofread": "Proofreading", "edit": "Language editing",
                "rewrite": "Rewriting", "liang": "Writing from an outline"}


def wa_j7(a):
    """Every open detector with scores (data/detectors/rates.csv, src/detectors/rates.py): the share of texts labelled
    AI at the detector's published threshold before ChatGPT's release, in each year after it, and on each kind of edited
    paragraph, with Wilson 95% intervals; the last row gives the texts behind each column."""
    d = read(a, "data/detectors/rates.csv")
    launch_year = int(str(a.cfg["chatgpt_launch"])[:4])
    years = sorted({int(g[5:]) for g in d.group if str(g).startswith("year:") and int(g[5:]) > launch_year})
    cols = ([("false_alarm", "all", "Online 2019 to 2022")]
            + [("by_year", f"year:{y}", str(y)) for y in years]
            + [("false_alarm" if t == "original" else "detection", f"edited:{t}", n) for t, n in EDITED_NAMES.items()])
    order = [x["name"] for x in a.cfg.get("detectors", {}).get("list", [])] or list(DETECTOR_NAMES)
    dets = [x for x in order if x in set(d.detector)] + sorted(set(d.detector) - set(order))
    rows, ns = [], {}
    for det in dets:
        g = d[d.detector == det]
        r = {"Detector": DETECTOR_NAMES.get(det, det)}
        for m, grp, name in cols:
            x = g[(g.measure == m) & (g.group == grp)]
            if len(x):
                x = x.iloc[0]
                r[name] = ci(x.share, x.ci_low, x.ci_high)
                ns.setdefault(name, []).append(int(x.n))
            else:
                r[name] = ""
        rows.append(r)
    rows.append({"Detector": "Texts", **{name: f"{max(v):,}" for name, v in ns.items()}})
    spread = max((max(v) - min(v) for v in ns.values()), default=0)
    start = S.as_date(a.cfg["baseline"]["start"])
    last = S.as_date(a.cfg["chatgpt_launch"]) - dt.timedelta(days=1)

    def long_date(x):
        return f"{x:%B} {x.day}, {x.year}"
    note = ("Share of texts labelled AI at each detector's published threshold, in percent [Wilson 95% "
            "interval]. A text is the abstract, introduction and conceptual background of an article, or its general "
            f"discussion, or one edited paragraph. Online 2019 to 2022: articles online from {long_date(start)} "
            f"to {long_date(last)}; the years after: by year of first online publication. Edited paragraphs: the same "
            "paragraphs as published and after a model proofread, language-edited or rewrote them, or wrote them from "
            "an outline, all models pooled. Texts: ")
    note += (f"the most texts that any detector scored in the column; the detectors' counts differ by at most "
             f"{spread:,}." if spread else "the texts in each column; every detector scored the same texts.")
    if "superannotate" in dets:
        note += (" SuperAnnotate is read at the band of its own package (a score above 0.7 is 'Probably LLM "
                 "Generated'), as published, not tuned on these texts.")
    return ("OPEN DETECTORS: THE SHARE OF TEXTS LABELLED AI BEFORE AND AFTER CHATGPT'S RELEASE AND ON THE EDITED "
            "PARAGRAPHS", pd.DataFrame(rows), note)


def open_detectors(a, d, public):
    """The open detectors are not in the paper or the web appendix. wa_j7's rows go to the shared
    materials (open_detectors.csv), and paper/tables/open_detectors.md has one line per detector: the share of texts
    labelled AI before ChatGPT's release and in the latest year, for a short table."""
    if public and not (a.data / F.ESTIMATES / "open_detectors.csv").exists():
        raise Skip("not in the shared materials")
    got = {}

    def compute(a):
        got["title"], t, got["note"] = wa_j7(a)
        return t
    t = F.frame(a, "open_detectors", compute)
    F.values(a, "open_detectors_title_and_note", lambda a: dict(got))
    years = [c for c in t.columns if str(c).isdigit()]
    before = "Online 2019 to 2022"
    short = t[["Detector", before] + years[-1:]]
    # more rows than a printed table may have: only the CSV, with its number of rows
    short.to_csv(d / "open_detectors.csv", index=False)
    if hasattr(a, "nums"):
        a.nums["open_detectors_rows"] = int(len(short))


def web_appendix_figure_e1(a):
    """One small panel for every marker that was counted, all journals together, per million words; in pages of at
    most 30 panels (web_appendix_figure_e1_1, web_appendix_figure_e1_2, ...). Returns the names written."""
    import web_appendix_figure_e2 as F4
    d, tested = F4.rows(a)
    if tested.empty:
        raise SystemExit("rates.csv has no marker of signs_tested.csv for the section of Figure WA-E2")
    signs = list(tested.sort_values("kept", key=lambda k: ~k.map(F4.truth), kind="stable").sign)
    names = []
    for p in range(0, len(signs), 30):
        name = f"web_appendix_figure_e1_{p // 30 + 1}"
        page_wa_e1(a, d, tested, signs[p:p + 30], name)
        names.append(name)
    return names


def page_wa_e1(a, d, tested, signs, name):
    import web_appendix_figure_e2 as F4
    F.style()
    hs = F.halves(a.cfg)
    labels = F.sign_labels(tested)
    ncol = 5
    nrow = int(np.ceil(len(signs) / ncol))
    height = 32 * nrow + 23  # millimetres: 32 for each row, 17 for the legend and the titles above, 6 below
    fig, axes = F.plt.subplots(nrow, ncol, figsize=(F.WIDTH, height * F.MM), squeeze=False)
    kept = dict(zip(tested.sign, tested.kept.map(F4.truth)))
    for i, s in enumerate(signs):
        ax = axes.flat[i]
        e = F.on_axis(d[d.sign == s], hs)
        F.marker_panel(ax, e, a.cfg, hs, F4.KEPT if kept.get(s) else F4.DROPPED)
        # a long name is wrapped to the panel's width, so that it never runs into the next panel's title
        ax.set_title(textwrap.fill(str(labels.get(s, s)), 21)
                     + ("" if e.is_rate.all() else "\n(value, not per words)"), pad=5, fontsize=6.5)
        if i % ncol == 0:
            ax.set_ylabel("Per million words")
    for ax in axes.flat[len(signs):]:
        ax.set_visible(False)
    # wide enough that a tick label such as '0.00' never reaches the last year of the panel to its left
    fig.subplots_adjust(hspace=1.15, wspace=0.6, top=1 - 21 / height, bottom=6 / height)
    keys = [F.plt.Line2D([], [], color=F4.KEPT, marker="o", ms=2.4, lw=0.9, label="Met every criterion"),
            F.plt.Line2D([], [], color=F4.DROPPED, marker="o", ms=2.4, lw=0.9, label="Did not"),
            F.plt.Rectangle((0, 0), 1, 1, color="#cfcac4", label="Band projected from the trend before ChatGPT")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 1 - 1 / height), ncol=3)
    F.save(fig, a.out, name)


def wa_a5(a):
    """Coverage of each measure by journal and year: one row per journal and stage, the years as columns
    (census_by_journal.stages_by_year)."""
    import census_by_journal as T1
    s = T1.stages_by_year(a)
    codes = [c.lower() for c, *_ in F.journals(a.cfg)]
    years = sorted(set(s.year) - {"", "nan"})
    rows = []
    for j in codes:
        for stage in T1.STAGES:
            g = s[(s.journal == j) & (s.stage == stage)]
            if stage not in set(s.stage):
                continue
            r = {"Journal": j.upper(), "Articles": stage}
            r.update({y: int(g[g.year == y].n.sum()) for y in years})
            r["All"] = int(g.n.sum())
            rows.append(r)
    for stage in [x for x in T1.STAGES if x in set(s.stage)]:
        g = s[s.stage == stage]
        r = {"Journal": "All", "Articles": stage}
        r.update({y: int(g[g.year == y].n.sum()) for y in years})
        r["All"] = int(g.n.sum())
        rows.append(r)
    return ("RESEARCH ARTICLES COVERED BY EACH MEASURE, BY JOURNAL AND YEAR OF FIRST ONLINE PUBLICATION",
            pd.DataFrame(rows),
            "Research articles: all research articles, reviews and meta-analyses of the census. Full text obtained: the articles whose PDF, "
            "publisher XML or author manuscript we obtained. Text checked against the PDF: the articles with at least "
            "one part (the abstract, introduction and conceptual background, or the general discussion) whose text we checked against the page images; Pangram, "
            "the distributional estimate and the markers score only these texts. Scored by Pangram: "
            "the articles that Pangram 4.1 scored; for JAMS and IJRM, a random subset drawn in equal turns from each "
            "half-year. In the distributional estimate: the articles whose abstract, introduction and conceptual background entered the estimate.")


TABLES = [
    ("WA-A1", wa_a1),
    ("WA-A2", wa_a2),
    ("WA-A3", wa_a3),
    ("WA-A5", wa_a4),
    ("WA-A4", wa_a5),
    ("WA-B1", wa_b1),
    ("WA-C1", wa_c1),
    ("WA-C2", wa_c2),
    ("WA-C3", PT.wa_c3),
    ("WA-C4", PT.wa_c4),
    ("WA-C5", PT.wa_c5),
    ("WA-C6", PT.wa_c6),
    ("WA-C7", wa_c7),
    ("WA-C8", wa_c8),
    ("WA-D1", wa_d3),
    ("WA-D2", wa_d4_journals),
    ("WA-D3", wa_d3_models),
    ("WA-D4", wa_d1),
    ("WA-E1", wa_e1),
    ("WA-G1", wa_f1),
    ("WA-G2", PT.wa_f3),
    ("WA-K1", lambda a: wa_g(a, "author_frequency", "THE ESTIMATE BY HOW OFTEN THE FIRST AUTHOR PUBLISHED IN THE YEAR")),
    ("WA-K2", lambda a: wa_g(a, "similarity", "THE ESTIMATE BY SIMILARITY TO THE NEAREST ARTICLE")),
    ("WA-K3", lambda a: wa_g(a, "length", "THE ESTIMATE BY ARTICLE LENGTH")),
    ("WA-K4", lambda a: wa_g(a, "article_class", "THE ESTIMATE FOR RESEARCH ARTICLES AND FOR REVIEWS AND "
                                                 "META-ANALYSES")),
    ("WA-J1", wa_h),
    ("WA-F1", wa_i1),
    ("WA-F2", wa_i2),
    ("WA-I8", lambda a: wa_j(a, "llm_topic_excluded", "THE ESTIMATE WITHOUT ARTICLES ABOUT LANGUAGE MODELS",
                             "Without articles about language models")),
    ("WA-I9", lambda a: wa_j(a, "scanned_excluded", "THE ESTIMATE WITHOUT ARTICLES WITH SCANNED PAGES",
                             "Without articles with scanned pages")),
    ("WA-I3", wa_j3),
    ("WA-I4", wa_j4),
    ("WA-I5", PT.wa_j5),
    ("WA-I6", lambda a: wa_j(a, "equal_crop", "THE ESTIMATE ON WHOLE SECTIONS AND ON EACH SECTION'S FIRST 255 WORDS",
                             "First 255 words of each section", group="first 255 words",
                             note=" The second column reads only each section's first 255 words, so that long "
                                  "and short sections weigh the same (Holzwarth and colleagues).")),
]


LABELS = {
    "estimate": "Distributional estimate", "pangram_ai": "Pangram: words AI-generated",
    "pangram_assisted": "Pangram: words AI-assisted", "marker_index": "Marker index",
    "original": "Original paragraphs", "proofread": "Proofreading", "language_edit": "Language editing",
    "rewrite": "Rewriting", "outline": "Writing from an outline", "all": "All models pooled",
    "frequent": "Frequent first author", "not frequent": "Other first authors", "shorter": "Shorter articles",
    "longer": "Longer articles", "more similar": "More similar", "less similar": "Less similar",
    "received before": "Received before Nov 30, 2022", "received after": "Received after Nov 30, 2022",
    "states use for writing": "States use of AI for writing", "none": "No such statement", "other": "Other regions",
    "after": "Online from 2023", "2022": "2022",
    "research article": "Research articles", "review or meta-analysis": "Reviews and meta-analyses",
}
ORDER = ["original", "proofread", "language_edit", "rewrite", "outline"]


def readable(t):
    """Codes in cells and column names become words: '2023H1' becomes '2023, Jan to Jun', 'language_edit' becomes
    'Language editing'. Rows of the edited set are put in the order of the editing, lightest first."""
    if "Editing" in t.columns:
        t = t.assign(_o=t.Editing.map({c: i for i, c in enumerate(ORDER)}))
        t = t.sort_values(["Measure", "_o"] if "Measure" in t.columns else ["_o"], kind="stable").drop(columns="_o")

    def word(v):
        if isinstance(v, str):
            if len(v) == 6 and v[:4].isdigit() and v[4] == "H" and v[5] in "12":
                return f"{v[:4]}, {'Jan to Jun' if v[5] == '1' else 'Jul to Dec'}"
            return LABELS.get(v, v)
        return v
    t = t.rename(columns={c: word(c) for c in t.columns})
    return t.apply(lambda col: col if pd.api.types.is_numeric_dtype(col) else col.map(word))


NUMBER = re.compile(r"^(?:[\s\d.,%+=\-–−()\[\]]|n =)*\d(?:[\s\d.,%+=\-–−()\[\]]|n =)*$")


def numeric(col):
    """A column of numbers (counts, shares, percentages, intervals), which is right-aligned."""
    if pd.api.types.is_bool_dtype(col):
        return False
    if pd.api.types.is_numeric_dtype(col):
        return True
    cells = [str(v) for v in col if not pd.isna(v) and str(v) != ""]
    return bool(cells) and all(NUMBER.match(v) for v in cells)


# Title Case for a table's title: every word capitalized
# except the small words inside the title; these keep their own form
KEEP_FORM = {w.upper(): w for w in ["AI", "LLM", "LLMs", "JCR", "JCP", "JMR", "JM", "JAMS", "IJRM", "PDF", "XML",
                                    "AUC", "CSV", "NBER", "SSRN", "ChatGPT", "ChatGPT's", "OpenAlex", "Crossref",
                                    "GPT", "US", "arXiv", "II", "III"]}
SMALL = {"a", "an", "the", "and", "or", "nor", "but", "of", "in", "on", "at", "to", "by", "for", "with", "from", "as",
         "per", "vs", "vs.", "into", "than", "over", "et", "al"}   # "Liang et al. (2025)" keeps its form


def title_case(title):
    """'THE SHARE OF TEXTS LABELLED AI BEFORE CHATGPT'S RELEASE' -> 'The Share of Texts Labelled AI Before ChatGPT's
    Release'; hyphenated words take a capital in each part ('AI-Generated', 'Half-Year'); numbers stay as they are."""
    words = title.split(" ")
    out = []
    for i, w in enumerate(words):
        parts = []
        for p in w.split("-"):
            lead = len(p) - len(p.lstrip("(\"'"))
            core, head = p[lead:], p[:lead]
            tail = ""
            while core and core[-1] in ",:;.)\"'" and core.upper() not in KEEP_FORM:
                core, tail = core[:-1], core[-1] + tail
            if core.upper() in KEEP_FORM:
                core = KEEP_FORM[core.upper()]
            elif core.lower() in SMALL and 0 < i < len(words) - 1 and not parts and not (out and out[-1].endswith(":")):
                core = core.lower()
            elif core and core[0].isalpha():
                core = core[0].upper() + core[1:].lower()
            parts.append(head + core + tail)
        out.append("-".join(parts))
    return " ".join(out)


def markdown(tid, title, t, note):
    cols = list(t.columns)
    lines = [f"Table {tid}: {title_case(title)}", "", "| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---:" if numeric(t[c]) else "---" for c in cols) + "|"]
    def cell(v):
        if pd.isna(v):
            return ""
        if isinstance(v, (int, np.integer)) or (isinstance(v, (float, np.floating)) and float(v).is_integer()
                                                 and abs(v) >= 1000):
            return f"{int(v):,}"
        return str(v)
    for _, r in t.iterrows():
        lines.append("| " + " | ".join(cell(v) for v in r) + " |")
    if note:
        lines += ["", f"Note: {note}"]
    return "\n".join(lines) + "\n"


# ---- the compact tables of the web appendix

MAIN_SECTION = "Abstract, introduction and background"


def _main_section(t):
    """The rows of the abstract, introduction and conceptual background, without the section column."""
    col = t.columns[0]
    return t[t[col] == MAIN_SECTION].drop(columns=[col]).reset_index(drop=True)


def _summed(t, by, drop=()):
    """Counts summed over the columns not in by (years or journals), with an All row."""
    num = [c for c in t.columns if c not in by and c not in drop]
    x = t[by + num].copy()
    for c in num:
        x[c] = pd.to_numeric(x[c].astype(str).str.replace(",", ""), errors="coerce")
    g = x.groupby(by, sort=False)[num].sum().reset_index()
    total = pd.DataFrame([{**{b: "All" if i == 0 else "" for i, b in enumerate(by)}, **g[num].sum().to_dict()}])
    return pd.concat([g, total], ignore_index=True)


def _weighted(t, by, weight, drop=()):
    """Percent columns averaged over the other rows, weighted by the count column weight."""
    num = [c for c in t.columns if c not in by and c not in drop and c != weight]
    x = t.copy()
    for c in num + [weight]:
        x[c] = pd.to_numeric(x[c].astype(str).str.replace(",", ""), errors="coerce")
    rows = []
    for key, g in x.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        w = g[weight]
        rows.append({**dict(zip(by, key)), weight: int(w.sum()),
                     **{c: round(float((g[c] * w).sum() / w.sum()), 1) if w.sum() else np.nan for c in num}})
    return pd.DataFrame(rows)


def _a5(t):
    """Each journal by measure, all years together."""
    return t.pivot_table(index="Journal", columns="Articles", values="All", aggfunc="first", sort=False).reset_index()[
        ["Journal"] + list(dict.fromkeys(t.Articles))]


# the rows that are not a tested sign, as src/markers/sign_numbers.py counts markers_outcome_tested: not counted,
# counted by a model on a sample only, the control, and a part reported with another sign (the em dash's variants)
NOT_TESTED = ("not counted", "counted by a model on a sample", "a control", "a part of ")


def _e1(t):
    """The signs that were tested (markers_outcome_tested), in five columns."""
    x = t[~t.Reason.astype(str).str.startswith(NOT_TESTED)]
    return x[["Marker", "Kind", "Model rate over original rate", "Trend before the release, per year", "Kept"]]


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")


def _a2(t):
    """Each journal by pairs of years (counts, so the pairs are sums)."""
    out = t[["Journal"]].copy()
    for y0, y1 in (("2019", "2020"), ("2021", "2022"), ("2023", "2024"), ("2025", "2026")):
        out[f"{y0} to {y1}"] = (_num(t[y0]) + _num(t[y1])).astype("Int64")
    out["All"] = _num(t["All"]).astype("Int64")
    return out


def _b1(t):
    """Each journal: the texts that passed and all texts, for each of the two parts."""
    rows = []
    for j, g in t.groupby("Journal", sort=False):
        r = {"Journal": j}
        for part, short in (("Abstract, introduction and background", "Abstract, introduction and background"),
                            ("General discussion", "General discussion")):
            p = g[g.Part == part]
            r[f"{short}: passed"] = int(_num(p.Passed).sum())
            r[f"{short}: all"] = int(_num(p.Total).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def _c1(t):
    """Each journal, the two parts and all years before the release together, weighted by texts."""
    x = _weighted(t, ["Journal"], "Texts", drop=("Year", "Part"))
    return x[["Journal", "Texts", "Any AI-generated passage (%)", "Words AI-generated (mean %)"]]


def _d4_ratio(t):
    """WA-D2 printed with six columns: the two years of the mean likelihood ratio minus 1 in one column, without
    their intervals (the full table has them)."""
    cols = [c for c in t.columns if c.endswith("mean likelihood ratio minus 1")]
    if len(cols) < 2:
        return t
    x = t.drop(columns=cols)
    x["Adapted, mean likelihood ratio minus 1, 2021; 2022"] = [
        "; ".join(str(r[c]).split(" [")[0] for c in cols) for _, r in t.iterrows()]
    return x


def _only(cols, rows=None):
    """The named columns (and, with rows, the rows whose first column is in rows)."""
    def fn(t):
        x = t if rows is None else t[t.iloc[:, 0].astype(str).isin(rows)]
        return x[[c for c in cols if c in x.columns]].reset_index(drop=True)
    return fn


def _g2(t):
    """The pooled rows, then the rows of writing from an outline in the latest half-year (the period that the Results
    correct), its months named in the column Measure."""
    pooled = t[t.Period == "Online from 2023"]
    half = t[t.Period.astype(str).str.contains(" to ") & (t["Kind of use"] == "Writing from an outline")]
    half = half.assign(Measure=half.Measure + ", " + half.Period)
    x = pd.concat([pooled, half]).drop(columns=["Period", "Edited paragraphs"], errors="ignore")
    return x.reset_index(drop=True)


def _c6(t):
    x = t[t.Words.astype(str) == "AI-generated"].drop(columns=["Words"])
    return x.reset_index(drop=True)


def _c8(t):
    x = t[t.Period.astype(str).str.startswith("Online from 2023")]
    return x[["Journal", "Articles in the census", "Articles scored", "Articles with an AI-generated passage",
              "Words labeled as AI-generated"]].reset_index(drop=True)


def _i1(t):
    x = _summed(t, ["Year"], drop=("Journal",))
    x["No statement of use"] = sum(_num(x[c]) for c in ("Not a statement of use", "None found") if c in x.columns)
    return x[[c for c in ("Year", "Writing", "Translation", "Research method or materials", "No statement of use",
                          "Not read") if c in x.columns]]


# the tables that the web appendix no longer prints: the full table is only the CSV of the shared materials
# (results/tables/wa-xx.csv), named in the text; each writes wa_<id>_rows, its number of rows
CSV_ONLY = {"WA-A1", "WA-C3", "WA-C5", "WA-E1", "WA-G1", "WA-K1", "WA-K2", "WA-K3", "WA-K4",
            "WA-J1", "WA-F2", "WA-I3", "WA-I4", "WA-I5", "WA-I6", "WA-I8", "WA-I9"}

# the name in a table's keys (wa_<key>_rows), which differs from its id for parts F to K and for WA-A4 and WA-A5
OLD_LETTER = {"F": "I", "G": "F", "H": "K", "I": "J", "J": "H", "K": "G"}
OLD_ID = {"WA-A4": "WA-A5", "WA-A5": "WA-A4",
          # part D in order of appearance (Dec 3): the keys keep the names of the earlier ids
          "WA-D1": "WA-D3", "WA-D2": "WA-D4", "WA-D3": "WA-DM", "WA-D4": "WA-D1"}


def key_id(tid):
    """The table's earlier id, lowercase without WA- (a1, j3), which names its keys."""
    tid = OLD_ID.get(tid, tid)
    rest = tid.split("-", 1)[1]
    return (OLD_LETTER.get(rest[0], rest[0]) + rest[1:]).lower()

COMPACT = {
    "WA-A2": (_a2, "each journal by two-year periods"),
    "WA-C4": (_only(["Period", "Texts", "Over 20% AI-generated", "Over 50% AI-generated", "Score 70% or more"]),
              "two shares of AI-generated words and the highest band of the AI-assistance score"),
    "WA-C6": (_c6, "the words labeled as AI-generated"),
    "WA-C7": (_only(["Period", "Articles scored", "Words labeled as AI-generated", "Sentences labeled as AI-generated",
                     "Articles with an AI-generated passage"]),
              "the words, sentences and articles labeled as AI-generated"),
    "WA-C8": (_c8, "the articles online from 2023"),
    "WA-D1": (_only(["Changes", "Root mean square in 2021 (percent)", "Mean error on known mixes (points)",
                     "Slope on known mixes", "Language editing minus published (points)",
                     "Writing from an outline minus published (points)"]),
              "language editing and writing from an outline among the edited paragraphs"),
    "WA-D2": (_d4_ratio, "the mean likelihood ratio minus 1 without its intervals"),
    "WA-D3": (_only(["Model", "Paragraphs sent", "Answers kept", "Answers discarded", "Median words, original",
                     "Median words, answer"]), "each model's counts without the reasons for discarding"),
    "WA-D4": (lambda t: _main_section(t)[lambda x: x.iloc[:, 0].astype(float).isin([0, 5, 10, 20, 25, 30, 35, 40, 50])]
              .reset_index(drop=True), "the abstract, introduction and conceptual background together, at nine "
              "known shares"),
    "WA-G2": (_g2, "the articles online from 2023, pooled, and, for writing from an outline, the latest half-year"),
    "WA-F1": (_i1, "each year, all journals together, with the articles that have no statement of use and those "
              "where none was found counted together", (", BY JOURNAL AND YEAR", ", BY YEAR")),
    "WA-A5": (lambda t: _summed(t, ["Journal"], drop=("Year",)), "each journal, all years together",
              (", BY JOURNAL AND YEAR", ", BY JOURNAL")),
    "WA-A4": (_a5, "each journal, all years together",
              (", BY JOURNAL AND YEAR OF FIRST ONLINE PUBLICATION", ", BY JOURNAL")),
    "WA-C1": (_c1, "each journal, both parts and all years from 2019 to 2022 together, the percentages weighted by "
              "texts", (", BY JOURNAL AND YEAR", ", BY JOURNAL")),
}


def compact(tid, t, title, note):
    """The table as printed in the web appendix, its title and note, and the full table (None when it is printed
    whole)."""
    if tid not in COMPACT:
        return t, title, note, None
    fn, what, *ending = COMPACT[tid]
    if ending and title.endswith(ending[0][0]):
        title = title[: -len(ending[0][0])] + ending[0][1]
    small = fn(t.copy())
    csv = f"results/tables/{tid.lower()}.csv"
    extra = (f"The table gives {what}; {csv} in the data and code that accompany the article contains every row "
             f"({len(t):,} rows).")
    return small, title, (note + " " + extra).strip(), t


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="*", default=None)
    known, rest = p.parse_known_args(argv)
    a = F.args(rest, __doc__)
    d = a.out / "paper" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    done, skipped = [], []
    a.nums = {}  # the numbers that the manuscript reads, filled by the tables that compute them
    # every form and word behind Figure 6, both periods, is the file results/tables/wa-e3.csv of the shared materials
    # (written by code/materials.py from data/markers/form_rates_by_period.csv); the legend names it
    a.nums["c6_rows_file"] = "WA-E3"
    public = F.from_estimates(a)
    shared = {}   # each table's title and note, for the shared materials
    for tid, fn in TABLES:
        if known.only and tid not in known.only:
            continue
        stem = "web_appendix_table_" + tid.split("-", 1)[1]
        if public and not (a.data / F.ESTIMATES / f"{stem}.csv").exists():
            skipped.append((tid, "not in the shared materials"))
            continue
        try:
            got = {}

            def compute(a, fn=fn):
                got["title"], t, got["note"] = fn(a)
                if t.astype(str).isin(list(F.SMALL.values())).any().any():
                    got["note"] += F.SMALL_NOTE
                return t
            # each table's rows as printed: shares and counts of groups, no row names an article
            t = F.frame(a, stem, compute)
            words = F.values(a, stem + "_title_and_note", lambda a: dict(got))
            title, note = words["title"], words["note"]
        except Skip as e:
            skipped.append((tid, str(e)))
            continue
        name = "wa_" + tid.split("-", 1)[1]  # paper/tables/wa_B1.md, the name that paper/build.py reads
        t = readable(t)
        if "Journal" in t.columns:  # the journals as readers know them (Marketing Science, not MKSC)
            names = {j["code"].upper(): F.journal_label(j) for j in a.cfg["journals"]}
            t["Journal"] = t.Journal.map(lambda v: names.get(str(v).upper(), v))
        # a column named by a journal's code takes the journal's name too (WA-I4's columns)
        t = t.rename(columns={c: F.journal_label(j) for j in a.cfg["journals"] for c in t.columns
                              if str(c) == j["code"].upper()})
        if tid in CSV_ONLY:   # not printed: the full table is only the CSV of the shared materials
            (d / "full").mkdir(exist_ok=True)
            t.to_csv(d / "full" / f"{tid.lower()}.csv", index=False)
            a.nums[f"wa_{key_id(tid)}_rows"] = int(len(t))
            done.append(tid + " (CSV only)")
            continue
        t, title, note, full = compact(tid, t, title, note)
        if full is not None:   # the full table for the shared materials (results/tables/wa-xx.csv)
            (d / "full").mkdir(exist_ok=True)
            full.to_csv(d / "full" / f"{tid.lower()}.csv", index=False)
        t.to_csv(d / f"{name}.csv", index=False)
        (d / f"{name}.md").write_text(markdown(tid, title, t, note), encoding="utf-8")
        done.append(tid)
    if not known.only or "WA-E1" in known.only:
        try:
            web_appendix_figure_e1(a)
            done.append("FIGURE WA-E1")
        except SystemExit as e:
            skipped.append(("FIGURE WA-E1", str(e)))
    if not known.only:
        try:
            open_detectors(a, d, public)
            done.append("OPEN DETECTORS")
        except Skip as e:
            skipped.append(("OPEN DETECTORS", str(e)))
    if not known.only:  # a partial run would drop the other tables' numbers
        nums = {k: v for k, v in a.nums.items() if not (isinstance(v, float) and not np.isfinite(v))}
        skipped += [(k, "not a finite number") for k in a.nums if k not in nums]
        nums = F.values(a, "web_appendix_numbers", lambda a: nums)
        F.write_numbers(a.out, "web_appendix_tables", "code/web_appendix_tables.py", nums)
    print("written:", ", ".join(done) or "none")
    for tid, why in skipped:
        print(f"skipped {tid}: {why}")
    return done, skipped


if __name__ == "__main__":
    main()
