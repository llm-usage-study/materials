"""The drawing kit of the conceptual figures, in the style of Nature Reviews figures (the nature-figure
skill, assets/conceptual-examples/code: build_fig1_v2.py, people.py, build_nrp_fig2_paths.py), copied here so that
the figures rebuild from this repository alone.

The page of the Journal of Marketing Research is portrait, 6.5 inches (165 mm) of text width, so a figure is 1240
units wide at 165 mm: one unit is 0.377 pt, as in the skill's figures, and `PT` units make one point.

    f = Fig(H)               a new figure, 1240 by H units
    f.text(...), f.rect(...), f.robot(...), f.person(...), f.arrow(...), f.halo(...), f.mark(...)
    f.highlighted(...)       a paragraph with coloured backgrounds for Pangram's windows
    f.save(path)             writes the SVG

Text widths are measured from the Arial font files through PIL (width()), never by drawing twice.
"""
import html
import math
from pathlib import Path
from functools import lru_cache

from PIL import ImageFont

W = 1240
MM = 165
PT = 1 / 0.3772
FONT = "Arial, Helvetica, sans-serif"
# one style for all eight figures of the paper, agreed with the figures drawn in matplotlib (analysis/figstyle.py) on
# Dec 2, 2026: Arial, panel letters 8 pt bold, labels 7 pt, nothing under 6.5 pt; the accent red #C8372D; grey #555555
LETTER, HEAD, LAB, SMALL = 8 * PT, 7 * PT, 7 * PT, 6.5 * PT
CARD = 6.5 * PT

INK, GREY, LIGHT, PANEL, RULE = "#222222", "#555555", "#9A9A9A", "#F6F6F4", "#D6D6D3"
ARROW = "#4A4A4A"
CORAL, TEAL = "#C8372D", "#3F8696"
CORAL_T, TEAL_T = "#F9DCD3", "#CFE6EB"
ICON = "#56677F"

# Pangram's three labels: the dark tone for marks and words, the tint for highlighted text
LABELS = {
    "human": ("#3F8696", "#CFE6EB", "Human-written"),
    "assisted": ("#9B6BB5", "#E9DCF1", "AI-assisted"),
    "generated": ("#C8372D", "#F9DCD3", "AI-generated"),
}
PANGRAM_LABEL = {"Human Written": "human", "AI-Assisted": "assisted", "AI-Generated": "generated"}

# one colour per family of models: (head, screen, darker tone for antennas and ears)
FAMILY = {
    "gpt": ("#5AAD78", "#2D6D4D", "#4A9565"),
    "claude": ("#E9A03C", "#3D4448", "#D78F2E"),
    "gemini": ("#4A74C1", "#2E4B82", "#3F67B0"),
}
DETECTOR = ("#56677F", "#2B3442", "#46566C")   # the robot that stands for Pangram's model: grey blue, no family

# people (people.py): skin, darker skin, hair, hair style, shirt, collar
LOOKS = [
    dict(skin="#E9B994", shade="#D79F78", hair="#3A2E2B", style="short", shirt="#4F6D8F", collar="#3E5A78"),
    dict(skin="#C98E66", shade="#B37851", hair="#2A2224", style="long", shirt="#D9825B", collar="#C26C46"),
    dict(skin="#8E5B3F", shade="#7A4C33", hair="#1E1A1A", style="short", shirt="#6BA07E", collar="#578A69"),
    dict(skin="#F1CBAA", shade="#E0B38E", hair="#9A6A3C", style="long", shirt="#8C78B4", collar="#76629F"),
    dict(skin="#B47A55", shade="#9E6744", hair="#3B2A22", style="bun", shirt="#5E8FB0", collar="#4B7A9A"),
    dict(skin="#E2AD86", shade="#CF9670", hair="#6B6B6B", style="short", shirt="#B8925A", collar="#A07D48"),
]


@lru_cache(maxsize=8)
def _font(bold, italic):
    name = {(False, False): "arial.ttf", (True, False): "arialbd.ttf", (False, True): "ariali.ttf",
            (True, True): "arialbi.ttf"}[(bold, italic)]
    path = Path(f"C:/Windows/Fonts/{name}")
    if not path.exists():   # elsewhere, the Arial (or its nearest match) that matplotlib finds
        import matplotlib.font_manager as fm
        path = fm.findfont(fm.FontProperties(family="Arial", weight="bold" if bold else "normal",
                                             style="italic" if italic else "normal"))
    return ImageFont.truetype(str(path), 1000)


def width(s, size, bold=False, italic=False):
    """The width of s in units at `size` units, measured from Arial's own metrics."""
    return _font(bold, italic).getlength(html.unescape(s)) * size / 1000


def wrap(s, size, maxw, bold=False):
    lines, cur = [], ""
    for word in s.split():
        trial = f"{cur} {word}".strip()
        if width(trial, size, bold) <= maxw or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def esc(s):
    return html.escape(s, quote=False)


class Fig:
    def __init__(self, h, w=W, mm=MM, bg="#FFFFFF"):
        self.w, self.h, self.out = w, h, []
        self.add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{mm}mm" height="{mm * h / w:.2f}mm" '
                 f'viewBox="0 0 {w} {h}">')
        self.add(f'<rect id="bg" x="0" y="0" width="{w}" height="{h}" fill="{bg}"/>')
        self.counts = {}

    def add(self, s):
        self.out.append(s)

    def panel(self, pid, x, y, w, h, row=None, col=None, label=None):
        """Record a panel or card that a reader compares with others (nothing is drawn); label is the (x, y) of its
        panel letter, if it has one. save() writes them, with their row and column groups, as <name>.layout.json for
        the skill's panel alignment audit."""
        self.__dict__.setdefault("panels", []).append(dict(id=pid, x=x, y=y, w=w, h=h, row=row, col=col, label=label))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.out + ["</svg>"]))
        panels = self.__dict__.get("panels", [])
        if panels:
            import json
            k = MM / 25.4 * 72 / self.w                  # points per unit
            hp = self.h * k

            def groups(field):
                g = {}
                for p in panels:
                    if p[field] is not None:
                        g.setdefault(p[field], []).append(p["id"])
                return [dict(id=f"{field}-{n}", panels=v) for n, v in g.items() if len(v) > 1]
            layout = dict(schema_version=1, figure=dict(width_pt=self.w * k, height_pt=hp),
                          panels=[dict(id=p["id"], bbox_pt=[p["x"] * k, hp - (p["y"] + p["h"]) * k,
                                                            (p["x"] + p["w"]) * k, hp - p["y"] * k],
                                       **({"panel_label_anchor_pt": [p["label"][0] * k, hp - p["label"][1] * k]}
                                          if p["label"] else {})) for p in panels],
                          row_groups=groups("row"), column_groups=groups("col"))
            with open(str(path)[:-4] + ".layout.json", "w", encoding="utf-8") as f:
                json.dump(layout, f, indent=1)
        return path

    # ---- text and shapes -------------------------------------------------------------------------------------------
    def text(self, x, y, s, size=LAB, anchor="middle", weight="normal", style="normal", fill=INK, extra="",
             raw=False):
        s = s if raw else esc(s)
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size:.1f}" font-weight="{weight}" '
                 f'font-style="{style}" text-anchor="{anchor}" fill="{fill}"{extra}>{s}</text>')

    def lines(self, x, y, lines, size=LAB, step=None, **kw):
        step = step or size * 1.3
        for i, s in enumerate(lines):
            self.text(x, y + i * step, s, size, **kw)
        return y + (len(lines) - 1) * step

    def rect(self, x, y, w, h, fill, rx=0, stroke=None, sw=1.2, extra=""):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st}{extra}/>')

    def circle(self, cx, cy, r, fill, stroke=None, sw=1.2):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"{st}/>')

    def line(self, x1, y1, x2, y2, stroke=ARROW, sw=1.6, dash=None, cap="round"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}" '
                 f'stroke-linecap="{cap}"{d}/>')

    def path(self, d, fill="none", stroke=None, sw=1.6, extra=""):
        st = f' stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"' if stroke else ""
        self.add(f'<path d="{d}" fill="{fill}"{st}{extra}/>')

    def arrow(self, x1, y1, x2, y2, w=3.0, head=12, colour=ARROW):
        ang = math.atan2(y2 - y1, x2 - x1)
        bx, by = x2 - head * math.cos(ang), y2 - head * math.sin(ang)
        px, py = -math.sin(ang) * head * 0.45, math.cos(ang) * head * 0.45
        self.add(f'<g><line x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{colour}" '
                 f'stroke-width="{w}" stroke-linecap="round"/><path d="M{x2:.1f},{y2:.1f} L{bx+px:.1f},{by+py:.1f} '
                 f'L{bx-px:.1f},{by-py:.1f} Z" fill="{colour}"/></g>')

    def halo(self, cx, cy, r=38, outer="#FCEDE9", inner="#F9DCD3"):
        """A glow as two flat discs (no blur)."""
        self.circle(cx, cy, r, outer)
        self.circle(cx, cy, r * 0.76, inner)

    def mark(self, cx, cy, ok, r=9, colour=None):
        """A tick (teal) or a cross (coral) in a disc."""
        self.circle(cx, cy, r, colour or (TEAL if ok else CORAL))
        k = r / 9
        if ok:
            self.path(f"M{cx-4.2*k:.1f},{cy+0.2*k:.1f} L{cx-1.2*k:.1f},{cy+3.6*k:.1f} L{cx+4.4*k:.1f},{cy-3.6*k:.1f}",
                      stroke="#FFFFFF", sw=2.2 * k)
        else:
            self.path(f"M{cx-3.6*k:.1f},{cy-3.6*k:.1f} L{cx+3.6*k:.1f},{cy+3.6*k:.1f} M{cx+3.6*k:.1f},{cy-3.6*k:.1f} "
                      f"L{cx-3.6*k:.1f},{cy+3.6*k:.1f}", stroke="#FFFFFF", sw=2.2 * k)

    def chip(self, cx, cy, word, fill="#EEEEEC", colour=INK, size=SMALL, bold=False):
        w = width(word, size, bold) + 22
        self.rect(cx - w / 2, cy - 11, w, 22, fill, rx=11)
        self.text(cx, cy + size * 0.35, word, size, fill=colour, weight="bold" if bold else "normal")
        return w

    def label_chip(self, cx, cy, kind, size=SMALL, text=None):
        dark, tint, name = LABELS[kind]
        return self.chip(cx, cy, text or name, fill=tint, colour=dark, size=size, bold=True)

    # ---- characters ----------------------------------------------------------------------------------------------
    def robot(self, cx, cy, s, colours, *, antenna="top", ears=True, body=None, eye="#FFFFFF", count=None):
        """A flat robot (two eyes and a smile; build_fig1_v2.robot). colours = (head, screen, dark)."""
        head, screen, dark = colours
        if count:
            self.counts[count] = self.counts.get(count, 0) + 1
        g = [f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">']
        hw, hh = 44, 34
        if antenna == "top":
            g.append(f'<line x1="0" y1="{-hh/2}" x2="0" y2="{-hh/2-8}" stroke="{dark}" stroke-width="2.6" '
                     f'stroke-linecap="round"/><circle cx="0" cy="{-hh/2-10.5}" r="3.4" fill="{dark}"/>')
        elif antenna == "sides":
            for sx in (-15, 15):
                g.append(f'<line x1="{sx}" y1="{-hh/2}" x2="{sx}" y2="{-hh/2-9}" stroke="{dark}" stroke-width="2.6" '
                         f'stroke-linecap="round"/><circle cx="{sx}" cy="{-hh/2-11}" r="3.1" fill="{dark}"/>')
        if ears:
            for sx in (-hw / 2 - 4.5, hw / 2 - 0.5):
                g.append(f'<rect x="{sx:.1f}" y="-7" width="5" height="14" rx="2.2" fill="{dark}"/>')
        if body:
            g.append(f'<path d="M-15,{hh/2-3} h30 a5,5 0 0 1 5,5 l-2,17 a5,5 0 0 1 -5,4 h-26 a5,5 0 0 1 -5,-4 l-2,-17 '
                     f'a5,5 0 0 1 5,-5 z" fill="{head}"/>')
        else:
            g.append(f'<rect x="-11" y="{hh/2+3}" width="22" height="4.2" rx="2.1" fill="{dark}"/>')
        g.append(f'<rect x="{-hw/2}" y="{-hh/2}" width="{hw}" height="{hh}" rx="10" fill="{head}" stroke="{dark}" '
                 f'stroke-width="1.6"/><rect x="-16" y="-11" width="32" height="21" rx="6.5" fill="{screen}"/>'
                 f'<circle cx="-7" cy="-3" r="2.8" fill="{eye}"/><circle cx="7" cy="-3" r="2.8" fill="{eye}"/>'
                 f'<path d="M-5.5,3.2 Q0,8.2 5.5,3.2" fill="none" stroke="{eye}" stroke-width="2.2" '
                 f'stroke-linecap="round"/>')
        g.append("</g>")
        self.add("".join(g))

    def person(self, cx, base_y, s=1.0, look=0, count=None):
        """A flat person, head and shoulders, whose shirt ends at base_y (people.character)."""
        L = LOOKS[look] if isinstance(look, int) else look
        if count:
            self.counts[count] = self.counts.get(count, 0) + 1
        y0 = base_y - 68 * s
        hc = y0 - 46 * s

        def p(dx, dy):
            return f"{cx + dx * s:.1f},{hc + dy * s:.1f}"
        a = self.add
        if L["style"] == "long":
            a(f'<path d="M{p(-33, -4)} C{p(-38, -46)} {p(38, -46)} {p(33, -4)} L{p(36, 40)} Q{p(0, 50)} {p(-36, 40)} Z" '
              f'fill="{L["hair"]}"/>')
        a(f'<path d="M{cx-78*s:.1f},{base_y:.1f} Q{cx-78*s:.1f},{y0+4*s:.1f} {cx:.1f},{y0:.1f} '
          f'Q{cx+78*s:.1f},{y0+4*s:.1f} {cx+78*s:.1f},{base_y:.1f} Z" fill="{L["shirt"]}"/>')
        a(f'<rect x="{cx-11*s:.1f}" y="{y0-22*s:.1f}" width="{22*s:.1f}" height="{26*s:.1f}" fill="{L["shade"]}"/>')
        a(f'<path d="M{cx-20*s:.1f},{y0+1*s:.1f} L{cx:.1f},{y0+19*s:.1f} L{cx+20*s:.1f},{y0+1*s:.1f} '
          f'L{cx+12*s:.1f},{y0-1*s:.1f} L{cx:.1f},{y0+10*s:.1f} L{cx-12*s:.1f},{y0-1*s:.1f} Z" fill="{L["collar"]}"/>')
        a(f'<path d="M{cx-12*s:.1f},{y0-1*s:.1f} L{cx:.1f},{y0+10*s:.1f} L{cx+12*s:.1f},{y0-1*s:.1f} Z" '
          f'fill="{L["shade"]}"/>')
        for side in (-1, 1):
            a(f'<ellipse cx="{cx + side*29*s:.1f}" cy="{hc + 5*s:.1f}" rx="{6*s:.1f}" ry="{8*s:.1f}" '
              f'fill="{L["shade"]}"/>')
        a(f'<ellipse cx="{cx:.1f}" cy="{hc:.1f}" rx="{29*s:.1f}" ry="{33*s:.1f}" fill="{L["skin"]}"/>')
        if L["style"] == "bun":
            a(f'<circle cx="{cx:.1f}" cy="{hc - 38*s:.1f}" r="{12*s:.1f}" fill="{L["hair"]}"/>')
        a(f'<path d="M{p(-31, 6)} C{p(-38, -50)} {p(38, -50)} {p(31, 6)} C{p(30, -6)} {p(26, -14)} {p(20, -16)} '
          f'C{p(8, -12)} {p(-8, -20)} {p(-18, -12)} C{p(-24, -8)} {p(-27, -2)} {p(-31, 6)} Z" fill="{L["hair"]}"/>')
        for side in (-1, 1):
            a(f'<path d="M{p(side*5, -5)} Q{p(side*10.5, -9.5)} {p(side*16, -5.5)}" fill="none" '
              f'stroke="{L["hair"]}" stroke-width="{2.3*s:.1f}" stroke-linecap="round"/>')
            a(f'<circle cx="{cx + side*10.5*s:.1f}" cy="{hc + 4*s:.1f}" r="{3.4*s:.1f}" fill="#2B2525"/>')
        a(f'<path d="M{p(-7, 15)} Q{p(0, 21)} {p(7, 15)}" fill="none" stroke="#8C4A3A" stroke-width="{2.3*s:.1f}" '
          f'stroke-linecap="round"/>')

    # ---- documents -------------------------------------------------------------------------------------------------
    def page(self, x, y, w, h, lines=None, colours=None, line_gap=None, fill="#FFFFFF", edge="#B9C2CC"):
        """A document card with grey lines; colours, if given, is one fill per line (a window's tint)."""
        self.rect(x, y, w, h, fill, rx=6, stroke=edge, sw=1.8)
        n = lines or max(3, int((h - 24) / 14))
        gap = line_gap or (h - 24) / n
        for i in range(n):
            ly = y + 14 + i * gap
            lw = (w - 28) * (0.62 if i == n - 1 else 1.0)
            c = colours[i] if colours and i < len(colours) and colours[i] else "#D3D8DE"
            self.rect(x + 14, ly, lw, max(4, gap * 0.45), c, rx=2)

    def highlighted(self, x, y, maxw, text, spans, size=SMALL, step=None, specimen=True, pad=1.5):
        """Draw `text` wrapped to maxw, with a coloured background under each character span.
        spans: [(start, end, kind)] over character offsets of text; kind in LABELS (or None for no colour).
        Each line is drawn as one <text> (data-specimen, so the word check leaves it out). Returns the bottom y."""
        step = step or size * 1.42
        words, pos, out = [], 0, []
        for w_ in text.split(" "):
            words.append((pos, w_))
            pos += len(w_) + 1
        lines, cur = [], []
        for start, w_ in words:
            trial = " ".join(t for _, t in cur + [(start, w_)])
            if cur and width(trial, size) > maxw:
                lines.append(cur)
                cur = [(start, w_)]
            else:
                cur.append((start, w_))
        if cur:
            lines.append(cur)
        tag = ' data-specimen="1"' if specimen else ""

        def kind_at(i):
            for a, b, k in spans:
                if a <= i < b:
                    return k
            return None
        for li, ws in enumerate(lines):
            ly = y + li * step
            s0 = ws[0][0]
            s = " ".join(t for _, t in ws)
            # backgrounds: runs of characters with the same kind
            run_start, run_kind = 0, kind_at(s0)
            for j in range(1, len(s) + 1):
                k = kind_at(s0 + j) if j < len(s) else object()
                if j == len(s) or k != run_kind:
                    if run_kind in LABELS:
                        x0 = x + width(s[:run_start], size)
                        x1 = x + width(s[:j], size)
                        self.rect(x0 - pad, ly - size * 0.86, x1 - x0 + 2 * pad, size * 1.16, LABELS[run_kind][1])
                    run_start, run_kind = j, k
            self.text(x, ly, s, size, anchor="start", extra=tag)
        return y + (len(lines) - 1) * step, len(lines)

    def panel_letter(self, x, y, letter, heading):
        self.text(x, y, letter, LETTER, anchor="start", weight="bold")
        self.text(x + 24, y, heading, HEAD, anchor="start")
