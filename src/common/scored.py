"""The articles that every measure scores: the census rows whose class is in census.scored_classes and whose first
online date is inside the window. Each article is written as the checked items' folders are named (the DOI with / as _, in lower
case), so that a step can test a folder with one lookup.

    from common import scored
    keep = scored.articles(cfg)            # {folder name in lower case: {"doi", "journal", "date_online", "class"}}
    keep.get(folder.name.lower())          # None: not scored (outside the window, an editorial, not in the census)
"""
import csv

from common import settings as S


def articles(cfg, census_path=None):
    f = S.at_root(census_path or cfg["model_text"]["census"])
    classes = set(cfg["census"]["scored_classes"])
    out = {}
    with open(f, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            # the census's own window flag also drops records that are not journal items (SSRN copies OpenAlex lists
            # under a journal), which the online date alone would keep
            in_window = r.get("in_window", "True") == "True"
            if r.get("class") in classes and in_window and S.in_window(r.get("date_online"), cfg):
                out[r["doi"].replace("/", "_").lower()] = dict(doi=r["doi"], journal=(r.get("journal") or "").lower(),
                                                               date_online=r["date_online"], cls=r["class"])
    return out
