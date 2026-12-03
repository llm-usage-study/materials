"""Figure 3: how the distributional estimate works, in four panels.

  a  A year's sentences, author unknown.
  b  The rates of two words in sentences by people and by models.
  c  The share of sentences written by a model, with the arithmetic.
  d  Each word's own share and the one share that fits all words.
Reads data/estimates/figure_3_words.json; writes paper/figures/figure_3.svg.

    python code/figure_3.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import draw as D  # noqa: E402

OUT = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(OUT, exist_ok=True)
DATA = json.load(open(os.path.join(HERE, "..", "data", "estimates", "figure_3_words.json"), encoding="utf-8"))
HUMAN, MODEL, UNKNOWN = D.TEAL, D.CORAL, "#C9CED4"
SHARE = round(100 * DATA["alpha_mle"])
ROWS = ["landscape", "crucially", "nuanced", "foundational", "shapes", "hence", "thus"]
PW, PH = 580, 300          # each panel's drawing area
XL, XR = 20, 640           # left and right panel x
YT, YB = 20, 420           # top and bottom panel y (titles)


def per_k(v):
    # one decimal up to 100, so that panel c's arithmetic agrees with its printed rates (0.71 x 1.1 + 0.29 x 12.9 = 4.5;
    # with 13 it gave 4.6, Gemini's second read, Dec 2)
    return f"{v:.2f}" if v < 1 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")


def mix_rate(v, s):
    """The rate per 1,000 of a word when s of 100 sentences use it at models' printed rate and the rest at people's."""
    return per_k((1 - s / 100) * float(per_k(v["human_per_k"])) + s / 100 * float(per_k(v["model_per_k"])))


def shown_alone(v):
    """The whole-number share that a word alone gives, as printed: the one nearest its exact share (at most 1.5 points
    away) for which the printed rates give the printed 2026 rate, so that panel c's arithmetic holds
    (write_numbers.shown_alone gives the same number to est_fig_shapes_alone_pct)."""
    exact = 100 * v["share_alone"]
    for s in sorted(range(101), key=lambda s: abs(s - exact)):
        if abs(s - exact) > 1.5:
            break
        if mix_rate(v, s) == per_k(v["y2026_per_k"]):
            return s
    raise SystemExit(f"no whole share within 1.5 points of {exact:.1f}% gives the printed 2026 rate "
                     f"{per_k(v['y2026_per_k'])} from the printed rates {per_k(v['human_per_k'])} and "
                     f"{per_k(v['model_per_k'])}")


def marks(f, x0, y0, colours):
    for i, c in enumerate(colours):
        r, k = divmod(i, 10)
        f.rect(x0 + k * 56, y0 + r * 22, 46, 12, c, rx=3)
    return y0 + 9 * 22 + 12


def panel_a(f):
    f.panel_letter(XL, YT + 20, "a", "2026's sentences, author unknown")
    f.panel("a", XL, YT + 50, PW, PH, row="top", col="left")
    marks(f, XL + 4, YT + 60, [UNKNOWN] * 100)


def panel_b(f):
    f.panel_letter(XR, YT + 20, "b", "People and models use some words at very different rates")
    f.panel("b", XR, YT + 50, PW, PH, row="top", col="right")
    y = YT + 76
    for word in ("shapes", "hence"):
        v = DATA["words"][word]
        f.text(XR + 4, y + 26, f"“{word}”", D.LAB, anchor="start", weight="bold", extra=' data-specimen="1"')
        scale = 260 / max(v["human_per_k"], v["model_per_k"])
        for j, (val, col, who) in enumerate(((v["human_per_k"], HUMAN, "People"), (v["model_per_k"], MODEL,
                                                                                    "Models"))):
            yy = y + j * 30
            f.text(XR + 140, yy + 16, who, D.SMALL, anchor="start", fill=col)
            w = max(3, scale * val)
            f.rect(XR + 220, yy + 2, w, 20, col)
            f.text(XR + 228 + w, yy + 18, per_k(val), D.SMALL, anchor="start", weight="bold", fill=col)
        y += 110
    f.text(XR + 4, y + 10, "Sentences with the word, per 1,000", D.SMALL, anchor="start", fill=D.GREY)


def panel_c(f):
    sh = DATA["words"]["shapes"]
    alone = shown_alone(sh)   # the share that "shapes" alone gives (est_fig_shapes_alone_pct)
    f.panel_letter(XL, YB + 20, "c", f"“Shapes” alone: {alone} of every 100 sentences at models' rate")
    f.text(XL + 24, YB + 20 + D.HEAD * 1.3, f"and {100 - alone} at people's rate give its rate in 2026", D.HEAD,
           anchor="start")
    f.panel("c", XL, YB + 50, PW, PH, row="bottom", col="left")
    yb = marks(f, XL + 4, YB + 70, [MODEL] * alone + [HUMAN] * (100 - alone))
    # the rate of "shapes" in this mixture, from the printed rates, so that the reader's arithmetic gives the printed
    # 2026 rate (est_fig_shapes_mix_per_k in write_numbers.py, which refuses when the two differ)
    mix = mix_rate(sh, alone)
    note = (f"If {100 - alone} sentences use “shapes” at people's rate ({per_k(sh['human_per_k'])} per 1,000) and "
            f"{alone} at models' rate ({per_k(sh['model_per_k'])} per 1,000), “shapes” appears in {mix} of every "
            f"1,000 sentences, its rate in 2026's articles.")
    for i, line in enumerate(D.wrap(note, D.SMALL, PW - 10)):
        f.text(XL + 4, yb + 34 + i * D.SMALL * 1.3, line, D.SMALL, anchor="start")


def panel_d(f):
    f.panel_letter(XR, YB + 20, "d", f"Each word alone gives a different share; all words together, {SHARE}%")
    f.panel("d", XR, YB + 50, PW, PH, row="bottom", col="right")
    x0, w = XR + 140, 420
    yt = YB + 76
    for t in (0, 50, 100):
        f.text(x0 + w * t / 100, yt, f"{t}%", D.SMALL, fill=D.GREY)
    rows = sorted(ROWS, key=lambda k: DATA["words"][k]["share_alone"])
    for i, wd in enumerate(rows):
        v = DATA["words"][wd]
        yy = yt + 30 + i * 27
        col = MODEL if v["model_per_k"] > v["human_per_k"] else HUMAN
        f.text(x0 - 16, yy + 6, f"“{wd}”", D.SMALL, anchor="end", extra=' data-specimen="1"')
        f.circle(x0 + w * v["share_alone"], yy, 7, col)
        label = shown_alone(v) if wd == "shapes" else round(100 * v["share_alone"])   # "shapes" as in panel c
        f.text(x0 + w * v["share_alone"] + 13, yy + 6, f"{label}%", D.SMALL,
               anchor="start", fill=col)
    yl = yt + 30 + (len(rows) - 1) * 27 + 24
    f.line(x0, yl, x0 + w, yl, stroke=D.INK, sw=1.4)
    px = x0 + w * DATA["alpha_mle"]
    f.rect(px - 4, yl - 13, 8, 26, D.INK)
    f.text(px, yl + 40, f"All words: {SHARE}%", D.LAB, weight="bold")


def build():
    f = D.Fig(860)
    panel_a(f)
    panel_b(f)
    panel_c(f)
    panel_d(f)
    ky = YB + 50 + PH + 66
    x = XL + 4
    for kind, col, lab in (("box", MODEL, "By a model"), ("box", HUMAN, "By people"),
                           ("bar", UNKNOWN, "Each bar is a sentence. In panel d, red dots are words models use more, "
                                            "teal dots words people use more.")):
        if kind == "box":
            f.rect(x, ky - 14, 18, 18, col)
            x += 26
        else:
            f.rect(x, ky - 11, 40, 12, col, rx=3)
            x += 50
        f.text(x, ky, lab, D.SMALL, anchor="start")
        x += D.width(lab, D.SMALL) + 36
    f.h = ky + 26
    f.out[0] = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{D.MM}mm" height="{D.MM * f.h / D.W:.2f}mm" '
                f'viewBox="0 0 {D.W} {f.h}">')
    f.out[1] = f'<rect id="bg" x="0" y="0" width="{D.W}" height="{f.h}" fill="#FFFFFF"/>'
    return f


if __name__ == "__main__":
    print("wrote", build().save(os.path.join(OUT, "figure_3.svg")))
