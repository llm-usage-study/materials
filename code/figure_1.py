"""Figure 1: why model text differs from human text.

  a  After one everyday stem, the probability of each candidate next word under a base model (trained only on human
     text) and under its instruction-tuned version in a chat.
  b  The share of sentences that contain each word, per 1,000, in articles of 2019 to 2021 and in model text written
     from them.
Reads data/estimates/figure_1_next_word.json (written with Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct) and
data/word_distributions/front__pooled.parquet; writes paper/figures/figure_1.svg.

    python code/figure_1.py
"""
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draw as D  # noqa: E402
import figure_1_data as FD  # noqa: E402

OUT = HERE.parent / "paper" / "figures"
LAB, SMALL, HEAD = D.LAB, D.SMALL, D.HEAD
TUNED = ("#D9584D", "#3D4448", "#B3302A")   # the tuned model's robot, in the red of the model side
TEAL_T, CORAL_T = D.TEAL_T, D.CORAL_T
SPEC = ' data-specimen="1"'


# ---- formats ---------------------------------------------------------------------------------------------------
def pct(v):
    return "<0.1%" if v < 0.1 else (f"{v:.1f}%" if v < 10 else f"{v:.0f}%")


def rate(v):
    return f"{v:.2f}" if v < 1 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")


def ratio(r):
    if r >= 1.5:
        return f"{r:.0f}× more", D.CORAL
    if r <= 1 / 1.5:
        return f"{1 / r:.0f}× more", D.TEAL     # more in human text: the row sits under that heading, in teal
    return "same", D.GREY


def logx(v, x0, x1, lo=0.1, hi=200):
    return x0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0)


# ---- shared pieces ---------------------------------------------------------------------------------------------
def stem_box(f, x, y, w, stem, centre=False):
    """The stem as a specimen line with a coral blank where the next word goes."""
    f.rect(x, y, w, 40, D.PANEL, rx=8)
    tw = D.width(stem, LAB, italic=True)
    sx = x + (w - tw - 70) / 2 if centre else x + 16
    f.text(sx, y + 26, stem, LAB, anchor="start", style="italic", extra=SPEC)
    f.line(sx + tw + 10, y + 29, sx + tw + 66, y + 29, stroke=D.CORAL, sw=2.4)


BASE_BOT = ("#A9B0B7", "#3D4448", "#8C949C")   # the base model's robot, grey: a model, not a person
BASE_TITLE, BASE_SUB = "Base model", "trained on human writing, before tuning"
TUNED_SUB = "after tuning, in a chat"


def subline(f, x, y, s, maxw):
    """A grey subline under a side title; when it is wider than maxw units, it breaks after its comma."""
    parts = [s] if D.width(s, SMALL) <= maxw else [t.strip() + c for t, c in zip(s.split(","), [",", ""])]
    f.lines(x, y, parts, SMALL, anchor="start", fill=D.GREY)


def side_title(f, x, y, title, colour, anchor="start"):
    f.text(x, y, title, LAB, anchor=anchor, weight="bold", fill=colour)


def coverage(f, x, y, n, colour, anchor="start"):
    f.text(x, y, f"{n:,} words", LAB, anchor=anchor, weight="bold", fill=colour)
    f.text(x, y + SMALL * 1.35, "together have 90% of the chance", SMALL, anchor=anchor, fill=D.GREY)


def legend_dots(f, x, y):
    f.circle(x, y - 5, 6, D.TEAL)
    f.text(x + 12, y, "Human sentences", SMALL, anchor="start", fill=D.INK)
    x2 = x + 24 + D.width("Human sentences", SMALL)
    f.circle(x2, y - 5, 6, D.CORAL)
    f.text(x2 + 12, y, "Model sentences", SMALL, anchor="start", fill=D.INK)


def dots_panel(f, b, x, y, w, groups=True):
    """Panel b as a dot chart on a log axis: a teal and a coral dot per word, with the ratio at the right.
    x, y: top left of the panel's body; w: its width. Returns the bottom y."""
    lab_w, rat_w = 92, 86
    x0, x1 = x + lab_w + 14, x + w - rat_w - 10
    legend_dots(f, x + lab_w + 14, y)
    cy = y + 34
    rows = []
    names = {"model": "More in model text", "alike": "Alike", "human": "More in human text"}
    last = None
    for r in b:
        if r["group"] != last:
            if groups:
                cy += 6
                f.text(x + lab_w, cy, names[r["group"]], SMALL, anchor="end", style="italic", fill=D.GREY)
                cy += 22
            last = r["group"]
        rows.append((cy, r))
        cy += 30
    top, bottom = y + 18, cy - 14
    for t in (0.1, 1, 10, 100):
        tx = logx(t, x0, x1)
        f.line(tx, top, tx, bottom, stroke=D.RULE, sw=1.0, cap="butt")
        f.text(tx, bottom + SMALL + 6, f"{t:g}", SMALL, fill=D.GREY)
    f.text((x0 + x1) / 2, bottom + 2 * SMALL + 16, "Sentences with the word, per 1,000 (log scale)", SMALL,
           fill=D.GREY)
    for ry, r in rows:
        hx, mx = logx(r["human"], x0, x1), logx(r["model"], x0, x1)
        f.text(x + lab_w, ry + 5, r["word"], LAB, anchor="end", style="italic", extra=SPEC)
        f.line(hx, ry, mx, ry, stroke="#B9B9B6", sw=3.0)
        f.circle(hx, ry, 7, D.TEAL)
        f.circle(mx, ry, 7, D.CORAL, stroke="#FFFFFF", sw=1.2)
        s, c = ratio(r["ratio"])
        f.text(x + w - rat_w, ry + 5, s, SMALL, anchor="start", weight="bold", fill=c)
    return bottom + 2 * SMALL + 16


def bars_column(f, words, key, x, y, colour, tint, label_w=62, bar_w=150, full=55.0, step=34):
    """One column of horizontal bars, a word and its probability per row. Returns the bottom y."""
    for i, wd in enumerate(words):
        ry = y + i * step
        f.text(x + label_w, ry + 5, wd["word"], LAB, anchor="end", style="italic", extra=SPEC)
        bw = max(1.5, bar_w * wd[key] / full)
        f.rect(x + label_w + 8, ry - 9, bw, 18, colour, rx=2)
        f.text(x + label_w + 8 + bw + 6, ry + 5, pct(wd[key]), SMALL, anchor="start", fill=D.INK)
    return y + (len(words) - 1) * step


# ---- design 1: a and b side by side --------------------------------------------------------------------------
def design1(a, b):
    f = D.Fig(530)
    f.panel("a", 20, 14, 600, 506, row="ab", label=(20, 34))
    f.panel("b", 650, 14, 570, 506, row="ab", label=(650, 34))
    f.panel_letter(20, 34, "a", "Picking the next word")
    stem_box(f, 20, 54, 580, a["stem"])
    for col, (x, key, colour, tint, title, sub) in enumerate((
            (20, "base", D.TEAL, TEAL_T, BASE_TITLE, BASE_SUB),
            (318, "tuned", D.CORAL, CORAL_T, "Tuned model", TUNED_SUB))):
        f.robot(x + 28, 140, 0.95, BASE_BOT if col == 0 else TUNED)
        side_title(f, x + 62, 140, title, colour)
        subline(f, x + 62, 140 + SMALL * 1.35, sub, 230)
        end = bars_column(f, a["words"], key, x, 222, colour, tint)
        coverage(f, x + 70, end + 52, a[f"n90_{key}"], colour)
    f.panel_letter(650, 34, "b", "Words in human and model sentences")
    dots_panel(f, b, 650, 78, 590)
    return f


# ---- design 2: a as piles of sampled picks, b below --------------------------------------------------------------
def pile(f, picks, x, w, base_y, colour, r=8, step=19):
    counts = sorted(Counter(picks).items(), key=lambda t: (-t[1], t[0]))
    gap = min(30, w / len(counts))
    x0 = x + (w - gap * (len(counts) - 1)) / 2
    for i, (word, n) in enumerate(counts):
        cx = x0 + i * gap
        for k in range(n):
            f.circle(cx, base_y - r - k * step, r, colour)
        f.text(cx + 5, base_y + 10, word, SMALL, anchor="end", style="italic",
               extra=SPEC + f' transform="rotate(-90 {cx + 5:.1f} {base_y + 10:.1f})"')
    return counts


def design2(a, b):
    f = D.Fig(1120)
    f.panel("a", 20, 14, 1200, 590, col="ab", label=(20, 34))
    f.panel("b", 20, 620, 1200, 490, col="ab", label=(20, 640))
    f.panel_letter(20, 34, "a", "Picking the next word, 24 times")
    stem_box(f, 20, 54, 1200, a["stem"], centre=True)
    halves = ((20, "base", D.TEAL, BASE_TITLE, BASE_SUB),
              (640, "tuned", D.CORAL, "Tuned model", TUNED_SUB))
    for x, key, colour, title, sub in halves:
        f.robot(x + 28, 142, 0.95, BASE_BOT if key == "base" else TUNED)
        side_title(f, x + 62, 142, title, colour)
        subline(f, x + 62, 142 + SMALL * 1.35, sub, 250)   # narrow enough to clear the count on the right
        coverage(f, x + 580, 142, a[f"n90_{key}"], colour, anchor="end")
        pile(f, a[f"picks_{key}"], x, 580, 470, colour)
        f.line(x, 470, x + 580, 470, stroke=D.RULE, sw=1.2, cap="butt")
    f.panel_letter(20, 640, "b", "Words in human and model sentences")
    dots_panel(f, b, 240, 684, 760)
    return f


# ---- design 3: both panels as mirrored bars, human to the left, model to the right -------------------------------
def design3(a, b):
    f = D.Fig(1040)
    cx, half = 620, 470
    f.panel_letter(20, 34, "a", "Picking the next word")
    stem_box(f, 20, 54, 1200, a["stem"], centre=True)
    f.robot(cx - 330, 144, 0.95, BASE_BOT)
    side_title(f, cx - 296, 142, BASE_TITLE, D.TEAL)
    subline(f, cx - 296, 142 + SMALL * 1.35, BASE_SUB, 360)
    f.robot(cx + 80, 144, 0.95, TUNED)
    side_title(f, cx + 114, 142, "Tuned model", D.CORAL)
    subline(f, cx + 114, 142 + SMALL * 1.35, TUNED_SUB, 360)
    full, gapw, y = 55.0, 46, 214
    for i, wd in enumerate(a["words"]):
        ry = y + i * 34
        f.text(cx, ry + 5, wd["word"], LAB, style="italic", extra=SPEC)
        lw, rw = half * wd["base"] / full, half * wd["tuned"] / full
        f.rect(cx - gapw - max(1.5, lw), ry - 9, max(1.5, lw), 18, D.TEAL, rx=2)
        f.rect(cx + gapw, ry - 9, max(1.5, rw), 18, D.CORAL, rx=2)
        f.text(cx - gapw - max(1.5, lw) - 6, ry + 5, pct(wd["base"]), SMALL, anchor="end")
        f.text(cx + gapw + max(1.5, rw) + 6, ry + 5, pct(wd["tuned"]), SMALL, anchor="start")
    end = y + (len(a["words"]) - 1) * 34
    coverage(f, cx - gapw, end + 50, a["n90_base"], D.TEAL, anchor="end")
    coverage(f, cx + gapw, end + 50, a["n90_tuned"], D.CORAL, anchor="start")

    # panel b: the ratio of the two rates (model sentences per 1,000 divided by human sentences per 1,000), every
    # word on one log axis, 1 marked as used alike (H11-concept's rule: paired words share one scale)
    yb, span, step, lo, hi = 560, 440, 34, 1 / 40, 40
    f.panel("a", 20, 14, 1200, yb - 34, col="ab", label=(20, 34))
    f.panel("b", 20, yb - 20, 1200, f.h - yb + 10, col="ab", label=(20, yb))
    f.panel_letter(20, yb, "b", "Words in human and model sentences")
    rx = lambda v: logx(v, cx - span, cx + span, lo=lo, hi=hi)  # noqa: E731
    f.text(cx - 24, yb + 44, "More in human text", LAB, anchor="end", weight="bold", fill=D.TEAL)
    f.text(cx + 24, yb + 44, "More in model text", LAB, anchor="start", weight="bold", fill=D.CORAL)
    top, ry = yb + 64, yb + 86
    rows = []
    for r in b:
        rows.append((ry, r))
        ry += step
    bottom = ry - step + 18
    for t in (1 / 30, 1 / 10, 1 / 3, 1, 3, 10, 30):
        tx = rx(t)
        if t == 1:
            f.line(tx, top, tx, bottom, stroke=D.ARROW, sw=1.4, cap="butt")
        else:
            f.line(tx, bottom - 8, tx, bottom, stroke=D.GREY, sw=1.0, cap="butt")
        lab = "1" if t == 1 else (f"{t:.0f}×" if t > 1 else f"1/{1 / t:.0f}")
        f.text(tx, bottom + SMALL + 6, lab, SMALL, fill=D.GREY)
    f.text(rx(1), bottom + 2 * SMALL + 14, "used alike", SMALL, weight="bold", fill=D.GREY)
    f.text(cx, bottom + 3 * SMALL + 26, "Sentences with the word in model text ÷ in human text (log scale)", SMALL,
           fill=D.GREY)
    for y0, r in rows:
        x1 = rx(r["ratio"])
        f.text(cx - span - 12, y0 + 5, r["word"], LAB, anchor="end", style="italic", extra=SPEC)
        colour = D.CORAL if r["ratio"] >= 1 else D.TEAL
        f.rect(min(cx, x1), y0 - 9, max(2.0, abs(x1 - cx)), 18, colour, rx=2)
        s, c = ratio(r["ratio"])
        if r["ratio"] >= 1:
            f.text(max(x1, cx + 2) + 8, y0 + 5, s, SMALL, anchor="start", weight="bold", fill=c)
        elif cx - x1 > D.width(s, SMALL) + 16:   # a long human-side bar: its number inside it, on the human side
            f.text(x1 + 8, y0 + 5, s, SMALL, anchor="start", weight="bold", fill="#FFFFFF")
        else:   # a short one: left of the bar
            f.text(min(x1, cx - 2) - 8, y0 + 5, s, SMALL, anchor="end", weight="bold", fill=c)
    return f


# ---- design 4: design 3's two panels side by side, as in design 1 -------------------------
def design4(a, b):
    f = D.Fig(560)
    # panel a: the two models' chances back to back
    ax, aw = 20, 600
    cx, half, gapw, full = ax + 300, 190, 46, 55.0
    f.panel("a", ax, 14, aw, 530, row="ab", label=(ax, 34))
    f.panel_letter(ax, 34, "a", "Picking the next word")
    stem_box(f, ax, 54, aw - 10, a["stem"], centre=True)
    f.robot(ax + 26, 146, 0.95, BASE_BOT)
    side_title(f, ax + 58, 142, BASE_TITLE, D.TEAL)
    subline(f, ax + 58, 142 + SMALL * 1.35, BASE_SUB, 210)
    f.robot(cx + 40, 146, 0.95, TUNED)
    side_title(f, cx + 72, 142, "Tuned model", D.CORAL)
    subline(f, cx + 72, 142 + SMALL * 1.35, TUNED_SUB, 210)
    y = 236
    for i, wd in enumerate(a["words"]):
        ry = y + i * 34
        f.text(cx, ry + 5, wd["word"], LAB, style="italic", extra=SPEC)
        lw, rw = half * wd["base"] / full, half * wd["tuned"] / full
        f.rect(cx - gapw - max(1.5, lw), ry - 9, max(1.5, lw), 18, D.TEAL, rx=2)
        f.rect(cx + gapw, ry - 9, max(1.5, rw), 18, D.CORAL, rx=2)
        f.text(cx - gapw - max(1.5, lw) - 6, ry + 5, pct(wd["base"]), SMALL, anchor="end")
        f.text(cx + gapw + max(1.5, rw) + 6, ry + 5, pct(wd["tuned"]), SMALL, anchor="start")
    end = y + (len(a["words"]) - 1) * 34
    coverage(f, cx - gapw, end + 50, a["n90_base"], D.TEAL, anchor="end")
    coverage(f, cx + gapw, end + 50, a["n90_tuned"], D.CORAL, anchor="start")

    # panel b: the ratio of the two rates per word, on one log axis, 1 marked as used alike
    bx, bw = 650, 570
    f.panel("b", bx, 14, bw, 530, row="ab", label=(bx, 34))
    f.panel_letter(bx, 34, "b", "Words in human and model sentences")
    cxb, span, step, lo, hi = bx + 100 + (bw - 100) / 2, 170, 34, 1 / 40, 40
    rx = lambda v: logx(v, cxb - span, cxb + span, lo=lo, hi=hi)  # noqa: E731
    f.text(cxb - 14, 100, "More in human text", LAB, anchor="end", weight="bold", fill=D.TEAL)
    f.text(cxb + 14, 100, "More in model text", LAB, anchor="start", weight="bold", fill=D.CORAL)
    top, ry = 116, 140
    rows = []
    for r in b:
        rows.append((ry, r))
        ry += step
    bottom = ry - step + 18
    for t in (1 / 30, 1 / 10, 1 / 3, 1, 3, 10, 30):
        tx = rx(t)
        if t == 1:
            f.line(tx, top, tx, bottom, stroke=D.ARROW, sw=1.4, cap="butt")
        else:
            f.line(tx, bottom - 8, tx, bottom, stroke=D.GREY, sw=1.0, cap="butt")
        lab = "1" if t == 1 else (f"{t:.0f}×" if t > 1 else f"1/{1 / t:.0f}")
        f.text(tx, bottom + SMALL + 6, lab, SMALL, fill=D.GREY)
    f.text(rx(1), bottom + 2 * SMALL + 14, "used alike", SMALL, weight="bold", fill=D.GREY)
    for i, line in enumerate(("Sentences with the word in model text", "÷ in human text (log scale)")):
        f.text(cxb, bottom + 3 * SMALL + 26 + i * SMALL * 1.25, line, SMALL, fill=D.GREY)
    for y0, r in rows:
        x1 = rx(r["ratio"])
        f.text(bx + 96, y0 + 5, r["word"], LAB, anchor="end", style="italic", extra=SPEC)
        colour = D.CORAL if r["ratio"] >= 1 else D.TEAL
        f.rect(min(cxb, x1), y0 - 9, max(2.0, abs(x1 - cxb)), 18, colour, rx=2)
        s, c = ratio(r["ratio"])
        if r["ratio"] >= 1:
            f.text(max(x1, cxb + 2) + 8, y0 + 5, s, SMALL, anchor="start", weight="bold", fill=c)
        elif cxb - x1 > D.width(s, SMALL) + 16:
            f.text(x1 + 8, y0 + 5, s, SMALL, anchor="start", weight="bold", fill="#FFFFFF")
        else:
            f.text(min(x1, cxb - 2) - 8, y0 + 5, s, SMALL, anchor="end", weight="bold", fill=c)
    return f


# ---- legends, with every number filled in from the data ---------------------------------------------------------
OPEN = ("After instruction tuning, {n90_tuned} words make up 90 percent of a small language model's probability for "
        "the next word of an everyday sentence, against {n90_base:,} words before tuning, and sentences that models "
        "write contain some words up to {rmax:.0f} times as often as sentences by human authors.")
A_BARS = ("(a) The probability of each next word after the stem “{stem}”, under Qwen2.5-0.5B (teal), a "
          "model trained only to predict human text, whose probabilities stand for the spread of words in human "
          "writing, and under Qwen2.5-0.5B-Instruct (red), the same model after instruction tuning, with the stem "
          "given as the start of its reply in a chat. The rows are the six most likely words under the first model "
          "and the four most likely under the second. The counts below the bars are the numbers of words that "
          "together make up 90 percent of each model's probability.")
A_PILE = ("(a) After the stem “{stem}”, 24 next words drawn at random from Qwen2.5-0.5B (teal), a model "
          "trained only to predict human text, whose probabilities stand for the spread of words in human writing, "
          "and 24 drawn from Qwen2.5-0.5B-Instruct (red), the same model after instruction tuning, with the stem "
          "given as the start of its reply in a chat. Each disc is one draw; the draws use each model's own "
          "probabilities over whole words, with a fixed seed. The tuned model drew “beach” {beach_t} times "
          "of 24, and the untuned model drew {distinct_b} different words. The counts at the top are the numbers of "
          "words that together make up 90 percent of each model's probability.")
B_DOTS = ("(b) The number of sentences per 1,000 that contain each word, in articles in our census that were online "
          "from 2019 to 2021 (teal), and in text that GPT, Claude and Gemini models wrote from paragraphs of the "
          "same articles (red; the three families weighted equally), on a log scale. The column on the right "
          "gives the ratio of the two.")
B_RATIO = ("(b) For each word, the share of sentences that contain it in text that GPT, Claude and Gemini models wrote "
           "from paragraphs of articles in our census online from 2019 to 2021 (the three families weighted equally), "
           "divided by the same share in the human sentences of those articles, on a log scale; a bar to the right "
           "(red) means that the models used the word more often, and a bar to the left (teal) less often.")
CLOSE = ("Of the {nstems} everyday stems that we tried, the tuned model's probability was more concentrated than the "
         "untuned model's on {narrower}; panel a shows the stem with the largest difference. The models ran on a "
         "processor; the stems and the code are in the shared materials.")


def legends(a, b):
    import json
    nw = json.loads((HERE.parent / "data" / "estimates" / "figure_1_next_word.json").read_text(encoding="utf-8"))
    ent = [s["entropy_nats"] for s in nw["stems"].values()]
    v = dict(stem=a["stem"], n90_base=a["n90_base"], n90_tuned=a["n90_tuned"],
             rmax=max(r["ratio"] for r in b), beach_t=a["picks_tuned"].count("beach"),
             distinct_b=len(set(a["picks_base"])), nstems=len(ent),
             narrower=sum(e["tuned"] < e["base"] for e in ent))
    body = {"d1": [A_BARS, B_DOTS], "d2": [A_PILE, B_DOTS], "d3": [A_BARS, B_RATIO]}
    out = ["# Legends of the figures on why model text differs from human text", "",
           "Written by why/build_fig1.py with every number read from the data; edit the templates there.", ""]
    for k, parts in body.items():
        out += [f"## why-fig1-{k}", "", " ".join(p.format(**v) for p in [OPEN] + parts + [CLOSE]), ""]
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    A, B = FD.panel_a(), FD.panel_b()
    print(design4(A, B).save(OUT / "figure_1.svg"))
