"""Figure 2: how Pangram labels a text.

  a  The three labels it learned from labeled examples, and Pangram 4.1's published error rates.
  b  The five steps from a new text to labeled segments.
Reads data/estimates/figure_2_numbers.json; writes paper/figures/figure_2.svg.

    python code/figure_2.py
"""
import json
import re
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import draw as D  # noqa: E402

OUT = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(OUT, exist_ok=True)
LAB = D.LABELS
PG = {k: v["value"] for k, v in json.load(open(os.path.join(HERE, "..", "data", "estimates", "figure_2_numbers.json"),
                                               encoding="utf-8")).items() if k.startswith("lit_pg41_")}


def label_lines(f, cx, y, s, maxw, fill=D.INK, bold=False):
    lines = s.split("|") if "|" in s else D.wrap(s, D.SMALL, maxw, bold=bold)
    for i, line in enumerate(lines):
        f.text(cx, y + i * D.SMALL * 1.22, line, D.SMALL, fill=fill, weight="bold" if bold else "normal")


def number(f, cx, cy, n):
    # one group: a numbered badge, whose number sits inside its disc on purpose (the dot check reads top-level dots)
    f.add(f'<g data-col="{n}" data-role="number">')
    f.circle(cx, cy, 13, D.CORAL)
    f.text(cx, cy + 6, str(n), D.SMALL, fill="#FFFFFF", weight="bold")
    f.add("</g>")


def chip(f, cx, cy, size):
    """Pangram's classifier as a computer chip:
    a square with pins on its four sides and a small network of linked nodes on its face, in the slate colour. One
    group, so the dot check (top-level dots only) leaves the nodes alone. Returns the half width with the pins."""
    body, dark, face = D.DETECTOR[0], D.DETECTOR[1], "#E8ECF1"
    h, pin, n = size / 2, size * 0.13, 4
    g = ["<g>"]
    for i in range(n):
        o = -h + size * (i + 0.5) / n
        for x1, y1, x2, y2 in ((cx + o, cy - h - pin, cx + o, cy - h), (cx + o, cy + h, cx + o, cy + h + pin),
                               (cx - h - pin, cy + o, cx - h, cy + o), (cx + h, cy + o, cx + h + pin, cy + o)):
            g.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{body}" '
                     f'stroke-width="{size * 0.05:.1f}" stroke-linecap="round"/>')
    g.append(f'<rect x="{cx - h:.1f}" y="{cy - h:.1f}" width="{size:.1f}" height="{size:.1f}" rx="{size * 0.1:.1f}" '
             f'fill="{body}"/>')
    k = h * 0.74
    g.append(f'<rect x="{cx - k:.1f}" y="{cy - k:.1f}" width="{2 * k:.1f}" height="{2 * k:.1f}" '
             f'rx="{size * 0.06:.1f}" fill="{face}"/>')
    layers = [(-0.5, (-0.4, 0.4)), (0.0, (-0.55, 0.0, 0.55)), (0.5, (-0.4, 0.4))]
    pts = [[(cx + lx * k * 1.2, cy + ly * k) for ly in ys] for lx, ys in layers]
    for a, b in zip(pts, pts[1:]):
        for p in a:
            for q in b:
                g.append(f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{dark}" '
                         f'stroke-width="{size * 0.025:.1f}"/>')
    for layer in pts:
        for x, y in layer:
            g.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size * 0.065:.1f}" fill="{dark}"/>')
    g.append("</g>")
    f.add("".join(g))
    return h + pin


def panel_a(f):
    f.panel_letter(20, 36, "a", "Pangram learned the three labels from labeled examples")
    cols = [(110, "human", "A person wrote it"), (285, "assisted", "A model edited it, keeping the meaning"),
            (460, "generated", "A model wrote it")]
    for cx, kind, caption in cols:
        if kind == "human":
            f.person(cx, 116, s=0.42, look=0)
        elif kind == "assisted":
            f.person(cx - 16, 116, s=0.42, look=1)
            f.robot(cx + 30, 98, 0.62, D.FAMILY["claude"])
        else:
            f.robot(cx, 92, 0.9, D.FAMILY["gpt"])
        f.page(cx - 32, 126, 64, 70, lines=4, colours=[LAB[kind][1]] * 4)
        f.label_chip(cx, 220, kind)
        label_lines(f, cx, 254, caption, 160, fill=D.GREY)
    f.arrow(545, 160, 600, 160)
    chip(f, 660, 144, 72)
    label_lines(f, 660, 220, "A neural network classifier", 150, bold=True)
    # Pangram 4.1's tests, from its model card. The card
    # does not say that these texts were held out from training, so the title says only whose tests they are.
    fp_n, fp = int(PG["lit_pg41_fp_n"]), int(PG["lit_pg41_fp"])
    one_in = round(fp_n / fp, -3)                     # 781,981 / 70 = 11,171, about 1 in 11,000
    x0 = 790
    f.rect(x0, 62, D.W - 20 - x0, 214, D.PANEL, rx=10)
    f.text(x0 + 20, 96, "Pangram 4.1's tests", D.SMALL, anchor="start", weight="bold")
    # FineWeb is named in the legend
    f.text(x0 + 20, 140, f"{fp_n:,} human-written web pages", D.SMALL, anchor="start")
    f.text(x0 + 20, 164, f"About 1 in {one_in:,.0f} labeled AI", D.SMALL, anchor="start", fill=D.CORAL,
           weight="bold")
    f.text(x0 + 20, 214, f"{int(PG['lit_pg41_fn_n']):,} texts from {int(PG['lit_pg41_generators'])} models",
           D.SMALL, anchor="start")
    f.text(x0 + 20, 238, f"{float(PG['lit_pg41_fnr_pct']):.2f}% missed", D.SMALL, anchor="start", fill=D.CORAL,
           weight="bold")


COLS = [140 + 240 * i for i in range(5)]   # five columns of equal width, 240 units each, from 20 to 1220
ARROW_LEN = 40                              # every arrow between two steps has this length


def group(f, col, role):
    f.add(f'<g data-col="{col}" data-role="{role}">')


def end(f):
    f.add("</g>")


def step_arrow(f, x_left, x_right, y, lengths):
    """An arrow of ARROW_LEN, centred in the space between two icons."""
    mid = (x_left + x_right) / 2
    assert x_right - x_left >= ARROW_LEN + 16, (x_left, x_right)
    f.arrow(mid - ARROW_LEN / 2, y, mid + ARROW_LEN / 2, y)
    lengths.append(ARROW_LEN)


def panel_b(f, y):
    """Five columns of equal width; in each, the number, the icon and the caption share one centre line. check_centres() measures it on the saved SVG."""
    f.panel_letter(20, y, "b", "How Pangram labels a new text")
    yn = y + 46                       # the numbers
    yi = yn + 84                      # the middle line of the icons, on which the arrows run
    yl = yi + 86                      # the captions
    c1, c2, c3, c4, c5 = COLS
    arrows = []
    captions = ["A new text,|50 words or more", "Windows of 512 tokens|that overlap",
                "A neural network|with four outputs", "A decoder combines three|of them into one label|per word",
                "The text in passages,|each with a label"]   # | marks the line break
    for k, (cx, cap) in enumerate(zip(COLS, captions), start=1):
        group(f, k, "caption")
        label_lines(f, cx, yl, cap, 200)
        end(f)
    # 1 a text
    group(f, 1, "icon")
    f.page(c1 - 32, yi - 42, 64, 84, lines=5)
    end(f)
    # 2 overlapping windows of 512 tokens: 12 tokens, three windows of 6 that overlap by 3
    n, step = 12, 10
    x0 = c2 - (n * step - (step - 6.5)) / 2
    group(f, 2, "icon")
    for i in range(n):
        f.rect(x0 + i * step, yi + 8, 6.5, 16, "#C9CED4", rx=1.5)
    for k, (a, b) in enumerate([(0, 6), (3, 9), (6, 12)]):
        xa, xb = x0 + a * step, x0 + b * step - (step - 6.5)
        lv = yi - 4 - (k % 2) * 16
        f.path(f"M{xa:.1f},{lv + 8:.1f} L{xa:.1f},{lv:.1f} L{xb:.1f},{lv:.1f} L{xb:.1f},{lv + 8:.1f}",
               stroke=D.GREY, sw=1.6)
    end(f)
    icon2_r = x0 + n * step - (step - 6.5)
    step_arrow(f, c1 + 32, x0, yi, arrows)
    # 3 the chip and its four outputs, as one group centred on the column
    heads = ["AI share", "Each word", "Mixed authorship", "Humanizer"]
    csize, fan, bw, bh, gap = 44, 22, 142, 24, 8
    chalf = csize / 2 + csize * 0.13                  # the chip's half width with its pins (chip())
    width3 = 2 * chalf + fan + bw
    left3 = c3 - width3 / 2
    chip_x, bx = left3 + chalf, left3 + 2 * chalf + fan
    tops = [yi - 2 * bh - 1.5 * gap + i * (bh + gap) for i in range(4)]
    group(f, 3, "icon")
    chip(f, chip_x, yi, csize)
    for t, h in zip(tops, heads):
        f.line(chip_x + chalf, yi, bx, t + bh / 2, stroke=D.RULE, sw=1.4)
        if h == "AI share":
            group(f, 3, "target")             # number 3 sits over this box
        f.rect(bx, t, bw, bh, "#FFFFFF", rx=6, stroke="#B9C2CC", sw=1.4)
        f.text(bx + bw / 2, t + bh / 2 + 6, h, D.SMALL)
        if h == "AI share":
            end(f)
    end(f)
    step_arrow(f, icon2_r, left3, yi, arrows)
    # 4 the decoder reads three outputs; the humanizer output is not one of them (report, 4.3.2). Drawn as Pangram's
    # own diagram draws it: a short chain of linked circles, one label settled for each word along the text, inside
    # a light box; three lines enter on its left, one arrow leaves on its right
    dw, dh = 124, 36
    dl, dr = c4 - dw / 2, c4 + dw / 2
    entries = [yi - 10, yi, yi + 10]
    for t, ye in zip(tops[:3], entries):
        f.line(bx + bw, t + bh / 2, dl, ye, stroke=D.ICON, sw=1.6)
    group(f, 4, "icon")
    f.rect(dl, yi - dh / 2, dw, dh, D.PANEL, rx=8, stroke="#B9C2CC", sw=1.4)
    xs = [c4 + (i - 2) * 22 for i in range(5)]
    f.add(f'<line x1="{xs[0]:.1f}" y1="{yi:.1f}" x2="{xs[-1]:.1f}" y2="{yi:.1f}" stroke="{D.ICON}" '
          f'stroke-width="1.6"/>')
    chain = "".join(f'<circle cx="{x:.1f}" cy="{yi:.1f}" r="7" fill="{LAB[k][0]}"/>'
                    for x, k in zip(xs, ("human", "human", "generated", "generated", "assisted")))
    f.add(f"<g>{chain}</g>")                          # one group, so the dot check (top-level dots) leaves it alone
    f.text(c4, yi + dh / 2 + 20, "Decoder", D.SMALL, fill=D.GREY)
    end(f)
    r4 = dw / 2                                       # the arrow to step 5 starts at the decoder's right edge
    # 5 the text in segments, each with a label, and the humanizer's answer under it
    lab_w = max(D.width(LAB[k][2], D.SMALL, bold=True) for k in LAB)
    pw, ph = 64, 90
    width5 = pw + 14 + lab_w
    px, py = c5 - width5 / 2, yi - 62
    yh = tops[3] + bh / 2                             # the humanizer's line runs at the height of its box
    group(f, 5, "icon")
    group(f, 5, "target")                             # number 5 sits over the document and its three labels
    f.rect(px, py, pw, ph, "#FFFFFF", rx=6, stroke="#B9C2CC", sw=1.8)
    kinds = ["human", "human", "generated", "generated", "assisted", "assisted"]
    for i, kind in enumerate(kinds):
        f.rect(px + 14, py + 14 + i * 11, pw - 28, 5, LAB[kind][0], rx=2)
    for j, kind in enumerate(("human", "generated", "assisted")):
        f.text(px + pw + 14, py + 14 + 22 * j + 8 + 6, LAB[kind][2], D.SMALL, anchor="start", fill=LAB[kind][0],
               weight="bold")
    end(f)
    f.text(c5, yh + 6, "Humanizer: yes or no", D.SMALL, fill=D.GREY)
    end(f)
    # the numbers: 1, 2 and 4 over their icons, 3 over the Segments box, 5 over the document and its labels (the
    # middle of that group, measured from the drawn labels)
    t5 = [px] + [px + pw + 14 + D.width(LAB[k][2], D.SMALL, bold=True) for k in ("human", "generated", "assisted")]
    centres = {1: c1, 2: c2, 3: bx + bw / 2, 4: c4, 5: (min(t5) + max(t5)) / 2}
    for k in range(1, 6):
        number(f, centres[k], yn, k)
    step_arrow(f, c4 + r4, px, yi, arrows)
    # the humanizer output runs by its own dashed line past the decoder to the output (Pangram's own diagram)
    hx = c5 - D.width("Humanizer: yes or no", D.SMALL) / 2 - 10
    f.path(f"M{bx + bw:.1f},{yh:.1f} L{hx - 10:.1f},{yh:.1f}", stroke=D.ICON, sw=1.6,
           extra=' stroke-dasharray="6 5"')
    f.path(f"M{hx:.1f},{yh:.1f} L{hx - 11:.1f},{yh - 5:.1f} L{hx - 11:.1f},{yh + 5:.1f} Z", fill=D.ICON)
    assert len(set(arrows)) == 1, arrows
    assert py + ph < yh - 12, "the document must end above the humanizer's line"
    return yl + 2 * D.SMALL * 1.22 + 22


def extents(el, box):
    """Grow box [x0, x1] by the horizontal extent of el and everything inside it."""
    tag = el.tag.rsplit("}", 1)[-1]
    num = lambda k: float(el.get(k, 0))  # noqa: E731
    if tag == "rect":
        box += [num("x"), num("x") + num("width")]
    elif tag == "circle":
        box += [num("cx") - num("r"), num("cx") + num("r")]
    elif tag == "line":
        box += [num("x1"), num("x2")]
    elif tag == "path":
        xs = [float(a) for a, _ in re.findall(r"(-?\d+\.?\d*),(-?\d+\.?\d*)", el.get("d", ""))]
        box += xs
    elif tag == "text":
        s = "".join(el.itertext())
        w = D.width(s, float(el.get("font-size")), bold=el.get("font-weight") == "bold")
        x = num("x")
        a = el.get("text-anchor", "start")
        box += [x - w / 2, x + w / 2] if a == "middle" else [x - w, x] if a == "end" else [x, x + w]
        return
    for child in el:
        extents(child, box)


def check_centres(svg):
    """The x centre of each column's number, icon and caption, read from the saved SVG; exit 1 when any two in a
    column differ by more than 1.5 pt."""
    import xml.etree.ElementTree as ET
    root = ET.parse(svg).getroot()
    rows, bad = [], []
    for k in range(1, 6):
        c = {}
        for g in root.iter():
            if g.get("data-col") == str(k):
                box = []
                extents(g, box)
                c[g.get("data-role")] = (min(box) + max(box)) / 2
        # the number over its named element; the icon and its caption share one centre line
        target = c.get("target", c["icon"])
        d_num = abs(c["number"] - target)
        d_cap = abs(c["icon"] - c["caption"])
        rows.append((k, c["number"], target, c["icon"], c["caption"], d_num / D.PT, d_cap / D.PT))
        if max(d_num, d_cap) > 1.5 * D.PT:
            bad.append(k)
    print("column  number  under it  icon     caption  number off (pt)  caption off (pt)")
    for k, n, t, i, cap, dn, dc in rows:
        print(f"{k:>6}  {n:7.1f} {t:8.1f} {i:8.1f} {cap:8.1f}  {dn:15.2f}  {dc:16.2f}")
    return bad


def build():
    f = D.Fig(700)
    panel_a(f)
    f.line(20, 296, D.W - 20, 296, stroke=D.RULE, sw=1.2)
    h = panel_b(f, 334)
    f.h = int(h)
    f.out[0] = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{D.MM}mm" height="{D.MM * f.h / D.W:.2f}mm" '
                f'viewBox="0 0 {D.W} {f.h}">')
    f.out[1] = f'<rect id="bg" x="0" y="0" width="{D.W}" height="{f.h}" fill="#FFFFFF"/>'
    return f


if __name__ == "__main__":
    path = build().save(os.path.join(OUT, "figure_2.svg"))
    print("wrote", path)
    bad = check_centres(path)
    if bad:
        sys.exit(f"columns {bad}: number, icon and caption are not on one centre line")
