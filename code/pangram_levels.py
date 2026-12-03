"""Pangram at the sentence and paragraph level, beside the article and word levels of pangram_prevalence.py.

Pangram labels windows of a text (character offsets into the text it returns, which keeps one line break per
paragraph). Each sentence takes the label of the window that holds its middle character; a paragraph is the text
between line breaks. By period (the years before ChatGPT pooled, then each year of first online publication), for the
seven journals pooled (keys pg_*) and the five scored first (keys pg5_*):
  sentences_generated, sentences_assisted   share of sentences in AI-generated and in AI-assisted windows
  paragraphs_any_generated                   share of paragraphs with at least one AI-generated sentence
  paragraphs_mostly_generated                share of paragraphs with more than half of their sentences AI-generated
Each share is the census's share estimated from the scored articles, with the finite-population correction
(pangram_prevalence.stratified()); an interval is printed only for a row with an incomplete stratum. Writes
results/pangram/levels.csv and paper/numbers/pangram_levels.json.
    python code/pangram_levels.py
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import scored  # noqa: E402

SENT = re.compile(r"(?<=[.!?])[\"”’)]?\s+(?=[A-Z0-9“\"(])")
LATER = {"jams", "ijrm"}


def returned_texts(root):
    """{(key, bulk_id): (returned text, [(start, end, label)])} from the saved result pages."""
    out = {}
    for d in (root / "data/pangram/raw").iterdir():
        for f in sorted(d.glob("results-*.json")):
            for it in json.loads(f.read_text(encoding="utf-8")).get("items", []):
                res = it.get("result") or {}
                if str(res.get("version")) != "4.1":
                    continue
                wins = [(int(w["start_index"]), int(w["end_index"]), w.get("label")) for w in res.get("windows") or []]
                out[(it["id"], d.name)] = (res.get("text") or "", wins)
    return out


def label_at(wins, i):
    for a, z, lab in wins:
        if a <= i < z:
            return lab
    return None


def P_half(date):
    """The half-year of an online date ('2024H1'), the stratum of Pangram's sample of JAMS and IJRM."""
    d = str(date or "")
    return f"{d[:4]}H{1 if int(d[5:7]) <= 6 else 2}" if len(d) >= 7 and d[5:7].isdigit() else "?"


def article_units(root, cfg, census=None, period_of=None, later=False, items=("front", "general_discussion")):
    """One entry per scored article of the five main journals, and with later=True of JAMS and IJRM too, each with its
    journal, half-year and period. census: the census file (default: the configured one); period_of(date, launch): its
    period (default: its year, the years before ChatGPT pooled as 'before'); Table 2 passes half-years. items: the
    parts of the article read (both by default; ('front',) for the abstract, introduction and conceptual background)."""
    keep = scored.articles(cfg, census)
    launch = str(cfg.get("cut") or cfg["chatgpt_launch"])[:10]   # the cut: every article of 2022 is before
    texts = returned_texts(root)
    latest = {}
    for line in (root / "data/pangram/items.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("set", "articles") == "articles" and r.get("item") in items:
            latest[r["key"]] = r
    arts = defaultdict(lambda: dict(sent=[], para=[]))
    for key, r in latest.items():
        row = keep.get(r["paper"].lower())
        if not row or (row["journal"] in LATER and not later) or (key, r["bulk_id"]) not in texts:
            continue
        a = arts[r["paper"]]
        a["journal"], a["half"], a["paper"] = row["journal"], P_half(row["date_online"]), r["paper"].lower()
        a["period"] = (period_of(row["date_online"], launch) if period_of
                       else "before" if row["date_online"] < launch else row["date_online"][:4])
        label_text(a, *texts[(key, r["bulk_id"])])
    return [dict(a) for a in arts.values() if a["sent"]]


def label_text(a, text, wins):
    """Adds one text's sentence labels to a['sent'] and its paragraphs (any AI-generated sentence, more than half
    AI-generated) to a['para']: each sentence takes the label of the window that contains its middle character."""
    pos = 0
    for para in text.split("\n"):
        start = text.find(para, pos)
        pos = start + len(para)
        if not para.strip():
            continue
        labs, p0 = [], 0
        for s in SENT.split(para):
            if not s.strip():
                continue
            s0 = para.find(s, p0)
            p0 = s0 + len(s)
            labs.append(label_at(wins, start + s0 + len(s) // 2))
        if labs:
            a["sent"].extend(labs)
            gen = sum(l == "AI-Generated" for l in labs)
            a["para"].append((gen > 0, gen / len(labs) > 0.5))


def edited_units(root):
    """One entry per scored text of the edited set (each paragraph as published or as a model edited it), with its
    task ('original', 'proofread', 'edit', 'rewrite', 'liang') and model, labelled by the same rule as the articles."""
    texts = returned_texts(root)
    latest = {}
    for line in (root / "data/pangram/items.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("set") == "edited":
            latest[r["key"]] = r
    out = []
    for key, r in latest.items():
        if (key, r.get("bulk_id")) not in texts:
            continue
        u = dict(sent=[], para=[], task=r.get("task"), model=r.get("model"), key=key)
        label_text(u, *texts[(key, r["bulk_id"])])
        if u["sent"]:
            out.append(u)
    return out


def parts(u):
    """Each measure of one article as (y, x): the measure on a group is the sum of w y over the sum of w x."""
    sent, para = u["sent"], u["para"]
    return dict(sentences_generated=(float(sum(s == "AI-Generated" for s in sent)), float(len(sent))),
                sentences_assisted=(float(sum(s == "AI-Assisted" for s in sent)), float(len(sent))),
                paragraphs_any_generated=(float(sum(p[0] for p in para)), float(len(para))),
                paragraphs_mostly_generated=(float(sum(p[1] for p in para)), float(len(para))))


def measures(group):
    """Each measure's value, each article weighted by its expansion weight w (1 when it has none)."""
    sums = defaultdict(lambda: [0.0, 0.0])
    for u in group:
        w = float(u.get("w", 1.0))
        for k, (y, x) in parts(u).items():
            sums[k][0] += w * y
            sums[k][1] += w * x
    return {k: (y / x if x > 0 else np.nan) for k, (y, x) in sums.items()}


def main():
    sys.path.insert(0, str(ROOT / "analysis"))
    import pangram_prevalence as P
    cfg = yaml.safe_load(open(ROOT / "config/study.yaml", encoding="utf-8"))
    arts = article_units(ROOT, cfg, later=True)
    pop = P.population(cfg)
    each = sorted({a["journal"] for a in arts})
    five = set(each) - LATER
    rows, nums = [], {}
    periods = ["before"] + sorted({a["period"] for a in arts} - {"before"})
    # the census of the seven journals ('all', keys pg_*) and the five scored first ('five', keys pg5_*), each the
    # census's share estimated from the scored articles, as in pangram_prevalence.stratified()
    for j, members, key in (("all", set(each), "pg"), ("five", five, "pg5")):
        later = set(periods) - {"before"}
        for p in periods + ["after"]:
            # 'after': every year from the cut pooled, each journal and half-year weighted as in the years
            want = later if p == "after" else {p}
            g = [a for a in arts if a["period"] in want and a["journal"] in members]
            if not g:
                continue
            strata = P.strata_of(pop, members, want)
            res = P.stratified(g, strata, parts)
            n, big_n, incomplete = P.coverage(g, strata)
            for k, (v, lo, hi) in res.items():
                rows.append(dict(journal=j, period=p, measure=k, n_articles=n, n_census=big_n,
                                 incomplete_strata=incomplete, n_sentences=sum(len(a["sent"]) for a in g),
                                 n_paragraphs=sum(len(a["para"]) for a in g), value=v, lo=lo, hi=hi))
                nums[f"{key}_{k}_{p}_pct"] = round(100 * v, 1)
                nums[f"{key}_{k}_{p}_lo_pct"] = round(100 * lo, 1)
                nums[f"{key}_{k}_{p}_hi_pct"] = round(100 * hi, 1)
    out = ROOT / "results/pangram/levels.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ROOT / "paper/numbers/pangram_levels.json").write_text(json.dumps(
        {k: {"value": v, "script": "code/pangram_levels.py"} for k, v in sorted(nums.items())}, indent=1) + "\n",
        encoding="utf-8")
    for r in rows:
        print(f"{r['journal']:5} {r['period']:7} {r['measure']:28} {100 * r['value']:5.1f} [{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]  "
              f"articles {r['n_articles']}, sentences {r['n_sentences']}, paragraphs {r['n_paragraphs']}")


if __name__ == "__main__":
    main()
