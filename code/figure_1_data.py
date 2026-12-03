"""The numbers of Figure 1, read from data/estimates/figure_1_next_word.json (panel a) and
data/word_distributions/front__pooled.parquet (panel b: logP, the log share of human sentences that contain the word,
from articles online 2019 to 2021; logQ, the same for sentences that GPT, Claude and Gemini models wrote from
paragraphs of those years, the three families pooled with equal weight).

Self-test: python code/figure_1_data.py
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
NEXT_WORD = REPO / "data" / "estimates" / "figure_1_next_word.json"
BANNED = {"carry", "carries", "carried", "carrying", "e", "g", "al", "et"}

# panel b: the words, in three groups (models use more, alike, people use more)
WORDS_B = [("model", ["crucially", "shapes", "foundational", "nuanced", "landscape"]),
           ("alike", ["product", "research"]),
           ("human", ["thus", "hence"])]


def panel_a():
    d = json.loads(NEXT_WORD.read_text(encoding="utf-8"))
    stem = d["figure_stem"]
    rows = d["stems"][stem]["rows"]
    top_base = sorted(rows, key=lambda r: -r["base"])[:6]
    top_tuned = sorted(rows, key=lambda r: -r["tuned"])[:4]
    keep = {r["token"] for r in top_base + top_tuned}
    words = [dict(word=r["token"].strip(), base=100 * r["base"], tuned=100 * r["tuned"])
             for r in sorted(rows, key=lambda r: -r["base"]) if r["token"] in keep]
    f = d["figure"]
    return dict(stem=stem, words=words, n90_base=f["base_n90"], n90_tuned=f["tuned_n90"],
                picks_base=f["base_picks"], picks_tuned=f["tuned_picks"], base=d["base"], tuned=d["tuned"])


def panel_b():
    import pandas as pd
    df = pd.read_parquet(REPO / "data" / "word_distributions" / "front__pooled.parquet").set_index("Word")
    out = []
    for group, words in WORDS_B:
        rows = []
        for w in words:
            assert w not in BANNED
            p, q = 1000 * math.exp(df.loc[w, "logP"]), 1000 * math.exp(df.loc[w, "logQ"])
            rows.append(dict(word=w, group=group, human=p, model=q, ratio=q / p))
        out += sorted(rows, key=lambda r: -r["ratio"])    # within a group, the largest ratio first
    return out


def selftest():
    a = panel_a()
    d = json.loads(NEXT_WORD.read_text(encoding="utf-8"))
    assert a["stem"] == d["figure_stem"] and a["stem"] in d["stems"], a["stem"]
    assert len(d["stems"]) >= 30, len(d["stems"])
    assert a["n90_base"] == d["stems"][a["stem"]]["base_n90"] and a["n90_tuned"] == d["stems"][a["stem"]]["tuned_n90"]
    assert len(a["picks_base"]) == len(a["picks_tuned"]) == 24
    b = panel_b()
    for g in ("model", "alike", "human"):
        rs = [r["ratio"] for r in b if r["group"] == g]
        assert rs == sorted(rs, reverse=True), (g, rs)
    for r in b:
        if r["group"] == "model":
            assert r["ratio"] > 4, r
        elif r["group"] == "alike":
            assert 0.8 < r["ratio"] < 1.25, r
        else:
            assert r["ratio"] < 0.3, r
    print("fig1_data selftest ok:", [(w["word"], round(w["base"], 1), round(w["tuned"], 1)) for w in a["words"]],
          a["n90_base"], a["n90_tuned"], [(r["word"], round(r["human"], 2), round(r["model"], 2)) for r in b])


if __name__ == "__main__":
    selftest()
