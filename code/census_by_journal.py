"""Table 1: research articles by journal and year of first online publication.

    python code/census_by_journal.py [--data <folder>] [--out <folder>]

Counts the articles that every measure scores (src/common/scored.py: the census classes in census.scored_classes,
online inside the window) in data/census/census.csv, by journal (in the order of config/study.yaml) and year, with
totals. Writes paper/tables/census_by_journal.csv (no printed table). The census's own numbers are reported by
code/census_tables.py, so this script writes none.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402
from common import scored  # noqa: E402


def table(a):
    arts = scored.articles(a.cfg, F.need(a.data / "data/census/census.csv"))
    d = pd.DataFrame(arts.values())
    d["year"] = d.date_online.str[:4].astype(int)
    codes = [c for c, *_ in F.journals(a.cfg)]
    t = d.groupby(["year", "journal"]).size().unstack(fill_value=0).reindex(columns=codes, fill_value=0)
    t.columns = [labels(a)[c] for c in t.columns]
    t["Total"] = t.sum(axis=1)
    t.loc["Total"] = t.sum()
    t.index = t.index.map(str)
    t.index.name = "Year"
    t = pd.concat([t, coverage(a, arts, codes)])
    t.index.name = "Year"
    return t


STAGES = ["Research articles", "Full text obtained", "Text checked against the PDF", "Scored by Pangram",
          "In the distributional estimate"]
CHECKED = "Text checked against the PDF"


def checked_rows(a):
    """The articles with at least one part checked against the page images, by journal and year, from the text check's
    records (code/checked_counts.py, keys checked_articles_<journal>_<year>): a frame of journal, year and n,
    empty while that file or those keys do not exist."""
    f = a.data / "paper/numbers/checked_counts.json"
    cols = ["journal", "year", "n"]
    if not f.exists():
        return pd.DataFrame(columns=cols)
    import json
    import re
    rows = []
    for k, v in json.loads(f.read_text(encoding="utf-8")).items():
        m = re.fullmatch(r"checked_articles_([a-z]+)_(\d{4})", k)
        if m:
            rows.append(dict(journal=m.group(1), year=m.group(2), n=int(v["value"])))
    return pd.DataFrame(rows, columns=cols)


def stages_by_year(a, arts=None):
    """The articles at each stage, by journal and year of first online publication: a frame of stage, journal (code,
    lower case), year and n. Research articles: the articles that every measure scores (Table 1's counts). Full
    text obtained: the census's research items in the window whose full text was obtained (census_tables.flow, the count that
    census_held reports). Checked text: checked_rows(). Scored by Pangram: code/pangram_prevalence.py's
    article table. In the distributional estimate: the front's articles of data/estimate/llm_modified_share.csv,
    summed over the half-years of each year. A stage whose file does not exist yet is left out."""
    census_f = a.data / "data/census/census.csv"
    if arts is None:
        arts = scored.articles(a.cfg, F.need(census_f))
    parts = [pd.DataFrame(dict(stage=STAGES[0], journal=[x["journal"].lower() for x in arts.values()],
                               year=[str(x["date_online"])[:4] for x in arts.values()]))]
    census = pd.read_csv(census_f, low_memory=False)
    if "main_text_held" in census.columns:
        import census_tables as C
        w = census[census["in_window"].astype(str) == "True"] if "in_window" in census.columns else census
        w = w[w["class"].isin(C.RESEARCH)] if "class" in w.columns else w
        held = w[w.main_text_held.astype(str) == "True"]
        parts.append(pd.DataFrame(dict(stage=STAGES[1], journal=held.journal.astype(str).str.lower(),
                                       year=held.date_online.astype(str).str[:4])))
    try:
        import pangram_prevalence as P
        pg = P.article_table(a.data, a.cfg, census_f, lambda d, *_: str(d or "")[:4])
        parts.append(pd.DataFrame(dict(stage="Scored by Pangram", journal=[x["journal"].lower() for x in pg.values()],
                                       year=[x["period"] for x in pg.values()])))
    except (FileNotFoundError, OSError):
        pass
    out = pd.concat(parts).groupby(["stage", "journal", "year"]).size().rename("n").reset_index()
    f = F.path(a, "data/estimate/llm_modified_share.csv")
    if f.exists():
        d = pd.read_csv(f, dtype={"period": str})
        d = d[(d.section == "front") & (d.family == "pooled") & (d.vocabulary == "all")
              & d.period.str.fullmatch(r"\d{4}H[12]")]
        e = d.assign(year=d.period.str[:4]).groupby(["journal", "year"]).n_articles.sum().rename("n").reset_index()
        out = pd.concat([out, e.assign(stage="In the distributional estimate")])
    chk = checked_rows(a)
    if len(chk):
        out = pd.concat([out, chk.assign(stage=CHECKED)])
    codes = [c.lower() for c, *_ in F.journals(a.cfg)]   # never the estimate's pooled rows ('all', 'five')
    return out[out.journal.isin(codes)][["stage", "journal", "year", "n"]]


def labels(a):
    """{code: the journal's name as readers know it} (figstyle.journal_label: Marketing Science, not MKSC)."""
    return {j["code"].lower(): F.journal_label(j) for j in a.cfg["journals"]}


def coverage(a, arts, codes):
    """Rows under the counts by year, one per stage after the first, by journal (stages_by_year summed over the
    years)."""
    s = stages_by_year(a, arts)
    s = s[s.stage != STAGES[0]]
    out = s.pivot_table(index="stage", columns="journal", values="n", aggfunc="sum", fill_value=0)
    out = out.reindex([x for x in STAGES if x in set(s.stage)]).reindex(columns=codes, fill_value=0)
    out.columns = [labels(a)[c] for c in codes]
    out["Total"] = out.sum(axis=1)
    out.index.name = None
    return out.astype(int)


def markdown(t):
    cols = [t.index.name] + list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] + ["---:"] * len(t.columns)) + "|"]
    for i, r in t.iterrows():
        lines.append("| " + " | ".join([str(i)] + [f"{int(v):,}" for v in r]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    a = F.args(argv, __doc__)
    # the counts by year and journal, and the coverage of each measure: no row names an article
    t = F.frame(a, "census_by_journal", lambda a: table(a).reset_index()).set_index("Year")
    t.index = t.index.map(str)
    d = a.out / "paper" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    t.to_csv(d / "census_by_journal.csv")
    # the census by journal and year has more rows than a printed table may have: only the CSV, in the materials


if __name__ == "__main__":
    main()
