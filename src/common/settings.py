"""Read config/study.yaml, the one place where the study's choices live (STRUCTURE.md, section 4).

Every step reads journals, dates, sections and models from here, never from its own constants:
    from common import settings as S
    cfg = S.load()
    for j in S.journals(cfg, ["jcr", "mksc"]): ...
    S.split_of("2022-12-05", cfg)   # None: after the baseline's end
"""
import datetime as dt
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "study.yaml"


def load(path=None):
    with open(path or CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path or CONFIG)
    return cfg


def at_root(p):
    """A path as given, or under the repository when it is relative."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def as_date(d):
    if d is None or d == "":
        return None
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    s = str(d).strip()[:10]
    try:  # a bare year or month has no day, and cannot be placed against a date in that year
        return dt.date.fromisoformat(s) if len(s) == 10 else None
    except ValueError:
        return None


def journals(cfg, codes=None):
    """The journals' entries, all of them or the ones whose codes are given (unknown codes are refused)."""
    known = {j["code"]: j for j in cfg["journals"]}
    if not codes:
        return list(known.values())
    bad = [c for c in codes if c not in known]
    if bad:
        raise SystemExit(f"unknown journal code(s) {bad}; config/study.yaml lists {sorted(known)}")
    return [known[c] for c in codes]


def journal_codes(cfg, codes=None):
    return [j["code"] for j in journals(cfg, codes)]


def model_text_journals(cfg):
    """The journals whose baseline paragraphs the model side and the edited set are drawn from: the five main journals,
    as drawn on Dec 1, 2026 (model_text.draw_journals). JAMS and IJRM, added later that night, are scored but do not
    change a draw that is final."""
    return list(cfg["model_text"].get("draw_journals") or journal_codes(cfg))


def sections(cfg):
    return list(cfg["sections"])


def between(d, span):
    d = as_date(d)
    return d is not None and as_date(span["start"]) <= d <= as_date(span["end"])


def in_window(d, cfg):
    return between(d, cfg["window"])


def split_of(d, cfg):
    """'fit' or 'validation' for a paper online in the baseline's two parts, else None (after the baseline's end, or
    with no full online date: a paper of 2022 with only its year cannot be placed before or after ChatGPT)."""
    b = cfg["baseline"]
    if between(d, b["fit"]):
        return "fit"
    if between(d, b["validation"]):
        return "validation"
    return None


def models(cfg, family=None, route=None):
    out = cfg["model_text"]["models"]
    if family:
        out = [m for m in out if m["family"] == family]
    if route:
        out = [m for m in out if m["route"] == route]
    return list(out)


def model(cfg, model_id):
    for m in cfg["model_text"]["models"]:
        if m["id"] == model_id:
            return m
    raise SystemExit(f"model {model_id!r} is not in config/study.yaml (model_text.models)")


def families(cfg):
    """{family: [model ids]} in the settings' order."""
    out = {}
    for m in cfg["model_text"]["models"]:
        out.setdefault(m["family"], []).append(m["id"])
    return out


def reachable(m, today=None):
    """False once the vendor no longer serves the model (its reachable_until has passed)."""
    until = as_date(m.get("reachable_until"))
    return until is None or (today or dt.date.today()) < until


def prompt_text(cfg, name):
    """A prompt file's text, read as UTF-8 and stripped (curly apostrophes kept)."""
    return at_root(cfg["model_text"]["prompts"][name]).read_text(encoding="utf-8").strip()
