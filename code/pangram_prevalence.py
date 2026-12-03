"""Pangram's measures of AI text in the articles, in every unit that the published studies use, by period.

For each period (year of first online publication, the years before ChatGPT pooled as the baseline), for the seven
journals pooled ('all', keys pg_*), the five scored first ('five', keys pg5_*) and each journal:
  articles_any_generated   share of articles with at least one window labelled AI-generated (Goldsmith-Pinkham 2026)
  articles_any_ai          share of articles with at least one window labelled AI-generated or AI-assisted
                           (Nyarko 2026: "any AI signal")
  articles_signal_over_5   share of articles whose AI-generated plus AI-assisted words exceed 5 percent (Nyarko 2026)
  articles_all_generated   share of articles in which every window is AI-generated (Goldsmith-Pinkham 2026)
  texts_over_20, texts_over_50   share of texts (front, general discussion) whose AI-generated share of words exceeds
                           20 and 50 percent (Caldara and Fernandez-Villaverde)
  band_<a>_<b>             share of texts whose word-weighted AI assistance score lies in Gartenberg and colleagues'
                           bands: under 15, 15 to 30, 30 to 70, over 70 percent
  words_generated, words_assisted   share of all words in windows labelled AI-generated and AI-assisted (Nyarko 2026)
Every share is the census's share estimated from the scored articles (stratified()): each article weighs N_h / n_h in
its journal and half-year, so a journal whose every article was scored gets its exact share, and the 95 percent
interval, with the finite-population correction, covers only the articles that Pangram did not score, treated as if
drawn at random from their stratum. prevalence.csv gives each row's scored articles, its census articles and its
number of incomplete strata (an interval is printed only when that number is above 0). Also writes
pg_n_articles_scored and pg_n_articles_census, in total and for each journal.
Writes results/pangram/prevalence.csv and paper/numbers/pangram_prevalence.json.
    python code/pangram_prevalence.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import scored  # noqa: E402

BANDS = [(0, 15), (15, 30), (30, 70), (70, 101)]
ITEMS = ("front", "general_discussion")   # the analysed parts of an article


def jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def period(date, launch):
    if date < launch:
        return "before"
    return date[:4]


def article_table(root, cfg, census=None, period_of=None):
    """One entry per scored article. census: the census file (default: the configured one); period_of(date, launch):
    the period of an article (default: its year, the years before ChatGPT pooled as 'before'); Figure 2 and Table 2
    pass half-years."""
    keep = scored.articles(cfg, census)
    period_of = period_of or period
    launch = str(cfg.get("cut") or cfg["chatgpt_launch"])[:10]   # the cut: every article of 2022 is before
    # the configured Pangram version only, the newest line for each text, and only the analysed parts of an article
    version = str(cfg.get("pangram", {}).get("version") or "4.1")
    newest = {}
    for r in jsonl(root / "data/pangram/items.jsonl"):
        if (r.get("set", "articles") == "articles" and str(r.get("version")) == version
                and r.get("item") in ITEMS):
            newest[r["key"]] = r
    items = list(newest.values())
    # only the windows of the text whose result is used (matched on key and sha256), each window once
    wins = defaultdict(dict)
    for w in jsonl(root / "data/pangram/windows.jsonl"):
        wins[(w["key"], w.get("sha256"))][w.get("window")] = w
    arts = {}
    for r in items:
        row = keep.get(r["paper"].lower())
        if not row:
            continue
        ws = list(wins.get((r["key"], r.get("sha256")), {}).values())
        words = sum(int(w.get("word_count") or 0) for w in ws)
        gen = sum(int(w.get("word_count") or 0) for w in ws if w.get("label") == "AI-Generated")
        ast = sum(int(w.get("word_count") or 0) for w in ws if w.get("label") == "AI-Assisted")
        score = (sum(float(w.get("ai_assistance_score") or 0) * int(w.get("word_count") or 0) for w in ws) / words
                 if words else 0.0)
        a = arts.setdefault(r["paper"].lower(), dict(journal=row["journal"], period=period_of(row["date_online"], launch),
                                             half=half(row["date_online"]), texts=[], words=0, gen=0, ast=0, n_win=0, n_gen_win=0, n_ai_win=0))
        a["texts"].append(dict(gen_share=gen / words if words else 0.0, score=score))
        a["words"] += words
        a["gen"] += gen
        a["ast"] += ast
        a["n_win"] += len(ws)
        a["n_gen_win"] += sum(1 for w in ws if w.get("label") == "AI-Generated")
        a["n_ai_win"] += sum(1 for w in ws if w.get("label") in ("AI-Generated", "AI-Assisted"))
    return arts


def measures(group, parts_of=None):
    """Each measure's value on a list of articles: the sum of w y over the sum of w x (parts()), where w is the
    article's expansion weight (weigh(); 1 when it has none), so that unweighted articles give the plain shares."""
    if not group:
        return {}
    parts_of = parts_of or parts
    sums = defaultdict(lambda: [0.0, 0.0])
    for a in group:
        w = float(a.get("w", 1.0))
        for k, (y, x) in parts_of(a).items():
            sums[k][0] += w * y
            sums[k][1] += w * x
    return {k: (y / x if x > 0 else 0.0) for k, (y, x) in sums.items()}


def half(date):
    """The half-year of an online date ('2024H1'), the stratum of src/pangram/step.py balanced_order."""
    d = str(date or "")
    return f"{d[:4]}H{1 if int(d[5:7]) <= 6 else 2}" if len(d) >= 7 and d[5:7].isdigit() else "?"


def parts(a):
    """Each measure of one article as (y, x): the measure on a group is the sum of y over the sum of x."""
    t = a["texts"]
    p = dict(
        articles_any_generated=(float(a["n_gen_win"] > 0), 1.0),
        articles_any_ai=(float(a["n_ai_win"] > 0), 1.0),
        articles_signal_over_5=(float((a["gen"] + a["ast"]) / max(a["words"], 1) > 0.05), 1.0),
        articles_all_generated=(float(a["n_win"] > 0 and a["n_gen_win"] == a["n_win"]), 1.0),
        texts_over_20=(float(sum(x["gen_share"] > 0.20 for x in t)), float(len(t))),
        texts_over_50=(float(sum(x["gen_share"] > 0.50 for x in t)), float(len(t))),
        words_generated=(float(a["gen"]), float(a["words"])),
        words_assisted=(float(a["ast"]), float(a["words"])),
    )
    for lo, hi in BANDS:
        p[f"band_{lo}_{min(hi, 100)}"] = (float(sum(lo <= 100 * x["score"] < hi for x in t)), float(len(t)))
    return p


def stratum(a):
    return (a["journal"].lower(), a["half"])


def weigh(group, population):
    """Give each article its expansion weight w = N_h / n_h, where the stratum h is its journal and half-year, N_h
    the census's scored articles in it (population: {(journal, half): N_h}) and n_h the articles of the group in it.
    A stratum that Pangram scored in full gives w = 1. Returns the group (the articles are changed in place)."""
    n = defaultdict(int)
    for a in group:
        n[stratum(a)] += 1
    for a in group:
        h = stratum(a)
        a["w"] = max(population.get(h, n[h]), n[h]) / n[h]
    return group


def stratified(group, population, parts_of=None):
    """The census's share of each measure, estimated from the scored articles, with the finite-population correction.
    The strata are journal by half-year, as in the balanced order in which
    Pangram scored JAMS and IJRM; population: {(journal, half): N_h}, the census's scored articles of each stratum in
    the group's period. Each article weighs w = N_h / n_h, and the share is R = sum w y / sum w x (parts()), so that
    a census with every stratum scored gives the plain share exactly. Variance, linearized on R: sum over strata of
    N_h^2 (1 - n_h / N_h) s_h^2 / n_h, divided by (sum w x)^2, where s_h^2 is the sample variance of y - R x over the
    stratum's articles; for a share of articles this is sum (N_h / N)^2 p_h (1 - p_h) / (n_h - 1) (1 - n_h / N_h). A
    stratum scored in full, or with one article, adds no variance. parts_of(article) gives each measure as (y, x),
    by default parts(); code/pangram_levels.py's units pass their own. Returns {measure: (value, lo, hi)}, the 95
    percent interval clipped to 0 and 1; coverage() says whether the share is exact."""
    parts_of = parts_of or parts
    by = defaultdict(list)
    for a in group:
        by[stratum(a)].append(parts_of(a))
    if not by:
        return {}
    out = {}
    for k in by[next(iter(by))][0]:
        num = den = 0.0
        cells = []
        for h, rows in by.items():
            n_h = len(rows)
            n_pop = max(population.get(h, n_h), n_h)
            y = np.array([r[k][0] for r in rows])
            x = np.array([r[k][1] for r in rows])
            num += n_pop / n_h * y.sum()
            den += n_pop / n_h * x.sum()
            cells.append((n_h, n_pop, y, x))
        if den <= 0:
            continue
        r = num / den
        var = sum(n_pop ** 2 * (1 - n_h / n_pop) * (y - r * x).var(ddof=1) / n_h
                  for n_h, n_pop, y, x in cells if 1 < n_h < n_pop) / den ** 2
        half_width = 1.96 * var ** 0.5
        # sampled strata with no event have no sample variance, so their unscored articles get the exact one-sided
        # 95 percent bound instead: with none of the n scored articles of those strata showing it, their share is at
        # most 1 - 0.05^(1/n), and that share of their unscored articles' text is added to the upper limit
        zero = [(n_h, n_pop, x) for n_h, n_pop, y, x in cells if n_h < n_pop and y.sum() == 0]
        n_zero = sum(n_h for n_h, _, _ in zero)
        extra = ((1 - 0.05 ** (1 / n_zero)) * sum((n_pop - n_h) * x.mean() for n_h, n_pop, x in zero) / den
                 if n_zero else 0.0)
        out[k] = (r, max(0.0, r - half_width), min(1.0, max(r + half_width, r + extra)))
    return out


def coverage(group, population):
    """(n, N, incomplete): the group's scored articles, the census's articles in the same strata, and the number of
    strata with fewer scored articles than the census has (a stratum with none scored counts). A share is exact only
    when incomplete is 0."""
    n = defaultdict(int)
    for a in group:
        n[stratum(a)] += 1
    big_n = sum(max(population.get(h, 0), n.get(h, 0)) for h in set(population) | set(n))
    incomplete = sum(1 for h in set(population) | set(n) if n.get(h, 0) < population.get(h, 0))
    return len(group), big_n, incomplete


CENSUS_COLUMNS = ("n_census", "incomplete_strata")


def require_census(d, name="results/pangram/prevalence.csv"):
    """Refuse a results file written before the census of the seven journals: without n_census and incomplete_strata
    every row would read as complete and print an exact value. Returns d."""
    missing = [c for c in CENSUS_COLUMNS if c not in d.columns]
    if missing:
        raise SystemExit(f"{name} has no column {', '.join(missing)}: it was written before the census of the seven "
                         "journals; run code/pangram_prevalence.py and code/pangram_levels.py again")
    return d


def population(cfg, census=None, period_of=None):
    """{(journal, period, half): N}: the census's scored articles by journal, period and half-year."""
    period_of = period_of or period
    launch = str(cfg.get("cut") or cfg["chatgpt_launch"])[:10]   # the cut: every article of 2022 is before
    out = defaultdict(int)
    for row in scored.articles(cfg, census).values():
        out[(row["journal"], period_of(row["date_online"], launch), half(row["date_online"]))] += 1
    return out


def half_population(cfg, census=None):
    """{(journal, half): N_h}: the census's scored articles by journal and half-year, every period together."""
    out = defaultdict(int)
    for row in scored.articles(cfg, census).values():
        out[(row["journal"], half(row["date_online"]))] += 1
    return dict(out)


def weighted_articles(root, cfg, census=None, period_of=None):
    """article_table's articles of the seven journals as a list, each with its expansion weight w (weigh()), for a
    script that pools them for its own periods."""
    arts = list(article_table(root, cfg, census, period_of).values())
    return weigh(arts, half_population(cfg, census))


def strata_of(pop, journal, periods):
    """The {(journal, half): N_h} over the given periods, for stratified(): of one journal, or of every journal when
    journal is None (the seven journals pooled), or of a set of journals."""
    journals = None if journal is None else {journal} if isinstance(journal, str) else set(journal)
    out = defaultdict(int)
    for (j, p, h), n in pop.items():
        if (journals is None or j in journals) and p in periods:
            out[(j, h)] += n
    return dict(out)


def with_intervals(group, n_boot, seed):
    point = measures(group)
    rng = np.random.default_rng(seed)
    boots = defaultdict(list)
    for _ in range(n_boot):
        sample = [group[i] for i in rng.integers(0, len(group), size=len(group))]
        for k, v in measures(sample).items():
            boots[k].append(v)
    return {k: (v, *np.percentile(boots[k], [2.5, 97.5])) for k, v in point.items()}


def main():
    cfg = yaml.safe_load(open(ROOT / "config/study.yaml", encoding="utf-8"))
    n_boot, seed = int(cfg["estimate"]["bootstrap"]), int(cfg["estimate"]["seed"])
    arts = article_table(ROOT, cfg)
    periods = ["before"] + sorted({a["period"] for a in arts.values()} - {"before"})
    # The census of the seven journals: 'all' pools the seven journals, 'five'
    # the five that were scored first; every pooled or journal row is the stratified estimate of the census's share
    # (stratified()), exact where every stratum was scored and with an interval while one is not.
    sampled = {j.lower() for j in (cfg["pangram"].get("after_main") or {}).get("journals") or []}
    each = sorted({a["journal"] for a in arts.values()})
    five = set(each) - sampled
    groups = [("all", set(each), "pg"), ("five", five, "pg5")] + [(j, {j}, f"pg_{j}") for j in each]
    pop = population(cfg)
    rows, nums = [], {}
    for j, members, key in groups:
        for p in periods + ["after"]:
            group = [a for a in arts.values() if a["journal"] in members
                     and (a["period"] == p or (p == "after" and a["period"] != "before"))]
            if not group:
                continue
            strata = strata_of(pop, members, {a["period"] for a in group} | ({p} if p != "after" else set()))
            res = stratified(group, strata)
            n, big_n, incomplete = coverage(group, strata)
            keys = j in ("all", "five") or p in ("before", "after")   # each journal's keys: before and after only
            for k, (v, lo, hi) in res.items():
                rows.append(dict(journal=j, period=p, measure=k, n_articles=n, n_census=big_n,
                                 incomplete_strata=incomplete, n_texts=sum(len(a["texts"]) for a in group),
                                 value=v, lo=lo, hi=hi))
                if keys:
                    nums[f"{key}_{k}_{p}_pct"] = round(100 * v, 1)
                    nums[f"{key}_{k}_{p}_lo_pct"] = round(100 * lo, 1)
                    nums[f"{key}_{k}_{p}_hi_pct"] = round(100 * hi, 1)
            if keys:
                nums[f"{key}_n_articles_{p}"] = n
                nums[f"{key}_n_census_{p}"] = big_n
    nums["pg_n_articles_scored"] = len(arts)
    for j in each:
        nums[f"pg_n_articles_scored_{j}"] = sum(1 for a in arts.values() if a["journal"] == j)
        nums[f"pg_n_articles_census_{j}"] = sum(n for (jj, _, _), n in pop.items() if jj == j)
    nums["pg_n_articles_census"] = sum(pop.values())
    out = ROOT / "results/pangram/prevalence.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ROOT / "paper/numbers/pangram_prevalence.json").write_text(json.dumps(
        {k: {"value": v, "script": "code/pangram_prevalence.py"} for k, v in sorted(nums.items())}, indent=1) + "\n",
        encoding="utf-8")
    print(f"{len(arts)} articles, {len(rows)} rows in {out}")


if __name__ == "__main__":
    main()
