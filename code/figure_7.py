"""Figure 7: how the writing of marketing journals changed from 2019 to 2022 to 2023 to 2026.

One bar per form: the percent change in its rate per 1,000 words, with its 95 percent interval (articles resampled
within each period) and the value printed. Red when the interval is above no change, blue when below, grey otherwise.
Each row's name is in bold, and under it a short real example from a paragraph that a model wrote or rewrote. Reads
results/tables/wa-e3.csv (every counted form and word, both periods) and data/estimates/figure_7_bootstrap.json;
writes paper/figures/figure_7.svg and paper/numbers/figure_7.json. The option --check, which tests each example word
for word against its paragraph, needs the paragraphs, which are not shared.

    python code/figure_7.py
"""
import json
import math
import os
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draw as D  # noqa: E402

REPO = HERE.parent
OUT = REPO / "paper" / "figures"
UP, DOWN, NONE = D.CORAL, D.TEAL, "#9AA4AE"
MAX_H = 1128         # 150 mm at the printed width of 165 mm
SPECIMEN = ' data-specimen="1"'   # quoted text, which the word check and the number check leave out

# Groups by kind only, each row in exactly one, none named by a result.
GROUPS = ["Word choice", "Joining words", "Sentence patterns", "Sentence structure", "Punctuation"]
KIND = {
    "common_ai_words": 0, "ev_reinhart2025_biber_f_07_second_person_pronouns": 0,
    "ev_reinhart2025_biber_f_47_hedges": 0, "ev_reinhart2025_biber_f_54_modal_predictive": 0,
    "ev_reinhart2025_biber_f_35_because": 1, "ev_reinhart2025_biber_f_37_if": 1, "ev_reinhart2025_biber_f_36_though": 1,
    "s_ing_tail": 2, "s_not_x_but_y": 2, "s_not_only": 2, "s_triplet": 2, "c_with_being": 2, "s_filler": 2,
    "ev_reinhart2025_biber_f_20_existential_there": 2, "c_there_was": 2,
    "g_inanimate_subject": 3, "g_stacked_nouns": 3, "g_reduced_orc": 3, "g_subject_verb_gap": 3,
    "colon_in_text": 4, "em_dash": 4, "semicolon": 4, "parenthesis": 4, "en_dash_spaced": 4,
    "p_realm_of": 0,
}
# (sign in form_rates_by_period.csv, name, example, paragraph id of the example, marker words of the example).
# Names are words. A row with no paragraph has an example line that is not a quote: the list of the AI words
#, the hedge words, or the two
# means of the distance between a subject and its verb (built from the data).
AI_WORDS = "delve, underscore, showcase, crucial, pivotal, intricate, additionally"
ROWS = [
    ("common_ai_words", "Common AI words", AI_WORDS, None, None),
    ("s_ing_tail", "-ing endings", "is revealed, indicating net harm.",
     "10.1287/mksc.2022.1353|abstract|p1|liang|gpt-5-2025-08-07", ["indicating"]),
    ("s_not_x_but_y", "Not X but Y", "not a flaw but a feature",
     "10.1002/jcpy.1243|introduction|p2|liang|gpt-5-2025-08-07", ["not", "but"]),
    ("s_triplet", "Lists of three", "how they think, feel, and act",
     "10.1002/jcpy.1163|theory|p5|liang|claude-sonnet-5-5", [", and"]),
    ("s_not_only", "Not only … but also", "not only read but also reply",
     "10.1287/mksc.2019.1215|theory|p1|liang|gpt-4.1-2025-04-14", ["not only"]),
    ("ev_reinhart2025_biber_f_07_second_person_pronouns", "You / your", "Your friend may be hurt",
     "10.1002/jcpy.1226|introduction|p1|liang|claude-sonnet-5-5", ["Your"]),
    # "Filler phrases" counts "in order to", "due to the fact that", "has the ability to" (markers/signs.py);
    # "it is important to note" is a separate sign (p_worth_noting)
    ("s_filler", "Filler phrases", "in order to study how",
     "10.1177/00222437211073579|introduction|p4|liang|claude-sonnet-5-5", ["in order to"]),
    ("c_with_being", "With X being Y", "with the brand being gifted",
     "10.1177/0022242919860802|general_discussion|p1|liang|gpt-5-2025-08-07", ["with", "being"]),
    ("colon_in_text", "Colons", "One is dread: consumers dislike imagining the event.",
     "10.1002/jcpy.1169|abstract|p1|liang|claude-sonnet-5-5", [":"]),
    ("em_dash", "Em dashes", "fallible—they can and do fail.",
     "10.1177/00222437221110139|abstract|p1|liang|claude-opus-4-5", ["—"]),
    ("semicolon", "Semicolons", "Readability is about effort; clarity is about grasp.",
     "10.1177/00222429211003560|theory|p4|liang|gpt-5-2025-08-07", [";"]),
    ("parenthesis", "Parentheses", "capacity (indexed by PDB levels)",
     "10.1093/jcr/ucaa067|theory|p7|liang|claude-sonnet-4-6", ["("]),
    ("g_inanimate_subject", "Inanimate subjects", "The paper argues that",
     "10.1287/mksc.2019.1202|general_discussion|p1|liang|gpt-4o-2024-08-06", ["paper argues"]),
    ("g_stacked_nouns", "Stacked nouns", "consumer behavior research",
     "10.1093/jcr/ucaa020|introduction|p4|liang|gpt-4o-2024-08-06", ["consumer behavior research"]),
    ("g_reduced_orc", "Dropped “that”", "the marketplace choices they make",
     "10.1177/00222429221078036|introduction|p4|liang|claude-sonnet-5-5", ["choices they"]),
    ("g_subject_verb_gap", "Subject far from its verb",
     "One of the oldest and most persistent threats to human safety is disease.",
     "10.1093/jcr/ucaa029|theory|p1|liang|claude-sonnet-5-5", ["is disease"]),
    ("ev_reinhart2025_biber_f_20_existential_there", "There is / there are", "There are boundary conditions.",
     "10.1002/jcpy.1129|general_discussion|p4|liang|gpt-5-2025-08-07", ["There are"]),
    ("ev_reinhart2025_biber_f_47_hedges", "Hedges", "“maybe”, “sort of”", None, None),
    ("ev_reinhart2025_biber_f_36_though", "Although / though", "Although customers generally conform to tipping",
     "10.1177/00222429221098698|theory|p2|liang|claude-sonnet-5-5", ["Although"]),
    ("ev_reinhart2025_biber_f_54_modal_predictive", "Will / would", "they would say that",
     "10.1177/00222429211007517|theory|p8|liang|gpt-5-2025-08-07", ["would"]),
    ("ev_reinhart2025_biber_f_37_if", "If / unless", "If so, competitors would lose sales.",
     "10.1287/mksc.2018.1138|abstract|p1|liang|claude-sonnet-5-5", ["If"]),
    ("ev_reinhart2025_biber_f_35_because", "Because", "because it wears out",
     "10.1177/0022242921993172|theory|p2|liang|claude-sonnet-5-5", ["because"]),
    ("en_dash_spaced", "En dashes", "remains intact – or even",
     "10.1287/mksc.2020.1223|general_discussion|p2|liang|gpt-4o-2024-08-06", [" – "]),
]
# Rows of the 8:01 PM list that the one AI-words row replaced; their examples are checked and kept for the web appendix.
DROPPED = [
    ("p_realm_of", "In the realm of / landscape of", "In the realm of sales",
     "10.1177/00222437221095097|introduction|p2|liang|gpt-4o-2024-08-06", ["realm of"]),
    # it also counts sentences that open with "There is", which overlaps "There is / there are"
    ("c_there_was", "“There was” statements", "There is little empirical basis for",
     "10.1177/00222437211058102|introduction|p2|liang|claude-sonnet-4-6", ["There is little"]),
]
# complete sentences may run past six words
LONG_OK = {"colon_in_text", "semicolon", "g_subject_verb_gap"}
NAME_SPECIMEN = {"s_not_x_but_y", "s_not_only", "g_reduced_orc"}


def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_examples():
    """Every quoted example is word for word in its paragraph and holds its marker words; at most six words each."""
    sys.path.insert(0, str(REPO / "src"))
    from common import settings as S  # noqa: E402
    step = _load(REPO / "src" / "markers" / "step.py", "step_for_c6")
    ex = _load(HERE / "examples.py", "examples_for_c6")
    texts = dict(ex.model_texts(S.load(), step))
    bad = []
    for sign, _, example, pid, words in ROWS + DROPPED:
        if pid is None:
            continue
        t = texts.get(pid)
        if t is None:
            bad.append(f"{sign}: no paragraph {pid}")
            continue
        if example not in t:
            bad.append(f"{sign}: '{example}' is not word for word in {pid}")
        if not all((w in example) if not w[0].isalpha() else re.search(rf"\b{re.escape(w)}", example) for w in words):
            bad.append(f"{sign}: '{example}' lacks its marker words {words}")
        if len(example.split()) > 6 and sign not in LONG_OK:
            bad.append(f"{sign}: '{example}' has more than six words")
    for b in bad:
        print("FAIL", b)
    print(f"{sum(r[3] is not None for r in ROWS + DROPPED)} quoted examples, {len(bad)} failures")
    return not bad


def data():
    per = pd.read_csv(REPO / "results" / "tables" / "wa-e3.csv").set_index("sign")
    rows = []
    for sign, name, example, _, _ in ROWS:
        g = KIND[sign]
        if sign not in per.index:       # the AI words' row until combined rate lands: name and words, no bar
            print(f"no data yet for {sign}: drawn without a bar")
            rows.append(dict(group=g, key=sign, label=name, example=example, ratio=None))
            continue
        p = per.loc[sign]
        scale = 1000 if p["unit"] == "per_million_words" else 1
        rows.append(dict(group=g, key=sign, label=name, example=example, ratio=p["ratio"], lo=p["lo"], hi=p["hi"],
                         unit=p["unit"], before=p["rate_before"] / scale, after=p["rate_after"] / scale))
    rows.sort(key=lambda r: (r["group"], -(r["ratio"] or 0)))
    num = {}
    for r in rows:
        k = r["key"]
        if r["ratio"] is None:
            continue
        num[f"c6_{k}_pct"] = int(round(100 * (r["ratio"] - 1)))
        num[f"c6_{k}_lo_pct"] = int(round(100 * (r["lo"] - 1)))
        num[f"c6_{k}_hi_pct"] = int(round(100 * (r["hi"] - 1)))
        num[f"c6_{k}_before"] = round(float(r["before"]), 2)
        num[f"c6_{k}_after"] = round(float(r["after"]), 2)
        # per million words, as Table WA-E1 gives them, so that a stated change can be read from its two rates
        # (per thousand words, a rare form's two rates both round to 0.1)
        if r["unit"] in ("per_million_words", "per_thousand_words"):
            num[f"c6_{k}_before_pm"] = int(round(float(r["before"]) * 1000))
            num[f"c6_{k}_after_pm"] = int(round(float(r["after"]) * 1000))
    num["c6_rows_n"] = len(rows)
    # the AI words' row counts every word of list together; its example line names seven and the number of others
    n_all = int(re.search(r"The (\d+) words", per.loc["common_ai_words", "label"]).group(1))
    # the legend's "among all N counted forms": every row of the file but the combined
    # AI-words row, which adds up other rows; and the counts with at least MIN_MATCHES uses in the two periods together,
    # the floor of src/markers/form_rates.py for the largest increases and decreases
    min_uses = 100
    forms = per.drop(index="common_ai_words")
    counts = forms[forms["kind"] == "count"]
    num["c6_forms_n"] = len(forms)
    num["c6_min_uses_n"] = min_uses
    num["c6_counts_n"] = len(counts)
    num["c6_counts_min_uses_n"] = int(((counts["matches_before"].fillna(0) + counts["matches_after"].fillna(0))
                                       >= min_uses).sum())
    # bootstrap samples behind the intervals: the default of src/markers/form_rates.py, which H4 ran (7:57 PM Central:
    # "2,000 bootstrap samples, articles resampled within each period")
    num["c6_boot_n"] = json.loads((REPO / "data" / "estimates" / "figure_7_bootstrap.json")
                                  .read_text(encoding="utf-8"))["bootstrap_samples"]
    num["c6_ai_words_n"] = n_all
    num["c6_ai_words_others_n"] = n_all - len(AI_WORDS.split(", "))
    script = "code/figure_7.py"
    (REPO / "paper" / "numbers").mkdir(parents=True, exist_ok=True)
    (REPO / "paper" / "numbers" / "figure_7.json").write_text(
        json.dumps({k: {"value": v, "script": script} for k, v in sorted(num.items())}, indent=1) + "\n",
        encoding="utf-8")
    return rows, num


def colour(r):
    return UP if r["lo"] > 1 else DOWN if r["hi"] < 1 else NONE


def pct_text(v):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v)}%"


def finish(f, h):
    f.h = int(h)
    f.out[0] = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{D.MM}mm" height="{D.MM * f.h / D.W:.2f}mm" '
                f'viewBox="0 0 {D.W} {f.h}">')
    f.out[1] = f'<rect id="bg" x="0" y="0" width="{D.W}" height="{f.h}" fill="#FFFFFF"/>'
    assert f.h <= MAX_H, f"{f.h} units tall, more than {MAX_H} (150 mm at 165 mm wide)"
    return f


def key_row(f, x, y, items):
    for col, lab in items:
        f.circle(x + 6, y - 5, 6, col)
        f.text(x + 18, y, lab, D.SMALL, anchor="start")
        x += 18 + D.width(lab, D.SMALL) + 28
    return x


CAP = 0.716   # Arial's capital height as a share of the font size


def figure(rows, num, grouped=True):
    fs, fe = D.LAB, 6.0 * D.PT          # name size; example size (6 pt)
    pitch, head, gap = (36 if grouped else 42.8), 26, 17   # row height; group heading; name line to example line
    labx, exx, x0, x1 = 20, 32, 420, 1130
    have = [r for r in rows if r["ratio"] is not None]
    lo_p = math.floor(min(100 * (r["lo"] - 1) for r in have) / 10) * 10 - 20
    hi_p = math.ceil(max(100 * (r["hi"] - 1) for r in have) / 50) * 50 + 10
    X = lambda p: x0 + (p - lo_p) / (hi_p - lo_p) * (x1 - x0)  # noqa: E731
    f = D.Fig(1400)
    f.text(labx, 30, "Change in marketing journals, 2023 to 2026 against 2019 to 2022", fs, anchor="start",
           weight="bold")
    key_row(f, labx, 58, [(UP, "Increased"), (DOWN, "Decreased"), (NONE, "No clear change (95% interval)")])
    top = 70
    placed, y = [], top
    if not grouped:     # one list, from the largest increase to the largest decrease
        y += 8
        for i, r in enumerate(sorted(rows, key=lambda r: -r["ratio"])):
            placed.append((r, y, i))
            y += pitch
    for g in range(len(GROUPS)) if grouped else ():
        y += head
        f.text(labx, y - 7, GROUPS[g], fs, anchor="start", weight="bold", fill=D.GREY)
        for i, r in enumerate([r for r in rows if r["group"] == g]):
            placed.append((r, y, i))
            y += pitch
    ybot = y + 4
    # the zero line runs through the rows; the other ticks are short marks on the axis
    f.line(X(0), top + 6, X(0), ybot, stroke=D.ARROW, sw=1.4, cap="butt")
    f.line(x0, ybot, x1, ybot, stroke=D.RULE, sw=1.0, cap="butt")
    for t in range(math.ceil(lo_p / 50) * 50, hi_p + 1, 50):
        f.line(X(t), ybot, X(t), ybot + 6, stroke=D.GREY, sw=1.0, cap="butt")
        f.text(X(t), ybot + fs + 8, pct_text(t) if t else "0", D.SMALL, fill=D.GREY)
    for r, ytop, i in placed:
        if i % 2:
            f.rect(labx - 8, ytop, D.W - 2 * (labx - 8), pitch, "#F3F2EE")
        # the row is one block: from the top of the name's capitals to the example's baseline, centred in the band;
        # the bar, its interval and its value are centred on the middle of that block
        block = CAP * fs + gap
        yb = ytop + (pitch - block) / 2 + CAP * fs     # baseline of the name
        ym = yb - CAP * fs + block / 2                  # middle of the block: the bar's centre
        k = r["key"]
        f.text(labx, yb, r["label"], fs, anchor="start", weight="bold",
               extra=SPECIMEN if k in NAME_SPECIMEN else "")
        if k == "common_ai_words":
            f.text(exx, yb + gap, r["example"], fe, anchor="start", fill=D.GREY, extra=SPECIMEN)
            f.text(exx + D.width(r["example"], fe), yb + gap, f", and {num['c6_ai_words_others_n']} others", fe,
                   anchor="start", fill=D.GREY)
        elif r["example"] is not None:
            f.text(exx, yb + gap, r["example"], fe, anchor="start", fill=D.GREY, extra=SPECIMEN)
        else:   # the distance between a subject and its verb: the two means
            f.text(exx, yb + gap, f"{num[f'c6_{k}_before']:.2f} words between them, then {num[f'c6_{k}_after']:.2f}",
                   fe, anchor="start", fill=D.GREY)
        if r["ratio"] is None:
            continue
        col = colour(r)
        p = num[f"c6_{k}_pct"]
        lo_v, hi_v = 100 * (r["lo"] - 1), 100 * (r["hi"] - 1)
        a, b = sorted((X(0), X(100 * (r["ratio"] - 1))))
        f.rect(a, ym - 8, max(b - a, 1.5), 16, col)
        f.line(X(lo_v), ym, X(hi_v), ym, stroke=D.INK, sw=1.5, cap="butt")
        for xe in (X(lo_v), X(hi_v)):
            f.line(xe, ym - 5, xe, ym + 5, stroke=D.INK, sw=1.5, cap="butt")
        vcol = col if col != NONE else D.GREY
        if p >= 0:
            f.text(max(X(hi_v), b) + 8, ym + D.SMALL * CAP / 2, pct_text(p), D.SMALL, anchor="start", fill=vcol,
                   weight="bold")
        else:
            f.text(min(X(lo_v), a) - 8, ym + D.SMALL * CAP / 2, pct_text(p), D.SMALL, anchor="end", fill=vcol,
                   weight="bold")
    f.panel("bars", x0, top, x1 - x0, ybot - top)
    ya = ybot + fs + 30
    f.text((x0 + x1) / 2, ya, "Percent change from 2019-2022 to 2023-2026",
           D.SMALL, fill=D.GREY)
    return finish(f, ya + 12)


def main():
    if "--check" in sys.argv:
        sys.exit(0 if check_examples() else 1)
    rows, num = data()
    # "show me the version with groups and the version without groups"
    OUT.mkdir(parents=True, exist_ok=True)
    print("wrote", figure(rows, num, False).save(os.path.join(OUT, "figure_7.svg")))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
