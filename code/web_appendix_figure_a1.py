"""Figure WA-A1: the flow chart of the study, from the census to the measures, with the number of articles at each step
(drawn as scale-development and meta-analysis papers draw theirs; a vector schematic by the nature-figure route).

    python code/web_appendix_figure_a1.py [--data <folder>] [--out <folder>]

Every count is computed here, from the same functions that the tables use:
- the census: code/census_tables.flow() on data/census/census.csv (the rows of Table WA-A1);
- research articles, full texts obtained, Pangram and the estimate: code/census_by_journal.stages_by_year() (Table 1, Table WA-A4);
- checked texts: paper/numbers/checked_counts.json (code/checked_counts.py, from the records of the text check);
- markers: the research articles with a section in data/markers/counts.parquet;
- statements of AI use: code/web_appendix_figure_f1.statements() (the articles whose file was searched).

Writes paper/figures/web_appendix_figure_a1.svg, and .pdf and .png where render_svg.py (headless Chromium through Playwright) is
present, and paper/numbers/web_appendix_figure_a1.json with the keys flow_* (see KEYS below).
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F  # noqa: E402

SCRIPT = "code/web_appendix_figure_a1.py"
HERE = Path(__file__).resolve().parent
# the SVG renderer (headless Chromium through Playwright), if a copy is placed beside this script
RENDER = HERE / "render_svg.py"
FONT = "Arial, Helvetica, sans-serif"
# the font that measures each label's width (Arial where it is installed, else matplotlib's nearest sans-serif)
FONT_FILE = F.matplotlib.font_manager.findfont("Arial")
W_MM = 165.0                    # JMR's text width on a portrait page, 6.5 inches
PT_PER_MM = 72 / 25.4
W = W_MM * PT_PER_MM            # the canvas in points: one drawing unit is one point at final size
SIZE = 7.0                      # body text, points
TITLE = 7.5                     # box titles, points
INK = "#1a1a1a"
LINE = "#4d4d4d"
MAIN_FILL = "#f2f2f2"
ACCENT_FILL = "#fbe3d9"          # the measures: the one accent
ACCENT_LINE = "#da7756"
EXCL_LINE = "#9a9a9a"


def census_rows(a):
    """{stage label: count over the seven journals} from census_tables.flow()."""
    import census_tables as C
    c = pd.read_csv(F.need(a.data / "data/census/census.csv"), low_memory=False)
    f = C.flow(c, a.cfg)
    return {str(s).strip(): int(n) for s, n in zip(f["stage"], f["All"])}


def find(rows, start):
    """The one row whose label is start, or else starts with it."""
    if start in rows:
        return rows[start]
    hits = [v for k, v in rows.items() if k.lower().startswith(start.lower())]
    if len(hits) != 1:
        raise SystemExit(f"census_tables.flow() has {len(hits)} rows starting with {start!r}")
    return hits[0]


PARTS = {"front", "general_discussion"}


def check_failed(a):
    """Articles whose check ran and failed: census/HELD-ITEMS.csv refuses every part of them (an article with one part
    that passed is included)."""
    f = a.data / "census/HELD-ITEMS.csv"
    if not f.exists():
        return 0
    h = pd.read_csv(f, dtype=str)
    parts = h[h["item"].isin(PARTS)].groupby(h.doi.str.lower())["item"].agg(set)
    return int(sum(PARTS <= s for s in parts))


def waiting_cut(a):
    """PDFs added to the census late (census/ADDED-PDF-MANIFEST.csv) whose texts are not yet recorded as checked
    (census/MISSING-PDF.csv, any status other than 'PDF added, texts checked'). A PDF added after MISSING-PDF.csv was
    last written still has the status 'missing' there, and counts here."""
    f, m = a.data / "census/MISSING-PDF.csv", a.data / "census/ADDED-PDF-MANIFEST.csv"
    if not f.exists():
        return 0
    status = pd.read_csv(f, dtype=str)
    status = dict(zip(status.doi.str.lower(), status.status.astype(str).str.strip()))
    if not m.exists():
        return sum(s == "PDF added" for s in status.values())
    added = set(pd.read_csv(m, dtype=str).doi.str.lower())
    return sum(status.get(d, "") != "PDF added, texts checked" for d in added)


def counts(a):
    """The flow chart's keys, each computed from the functions that the tables use."""
    import census_by_journal as T1
    r = census_rows(a)
    k = {
        "flow_records_found": find(r, "Records found"),
        "flow_duplicates": find(r, "Second DOIs"),
        "flow_items": find(r, "Items"),
        "flow_not_journal_item": find(r, "Not a journal item"),
        "flow_before_window": find(r, "Online before the window"),
        "flow_in_window": find(r, "Items online"),
        "flow_editorial": find(r, "of which editorial"),
        "flow_commentary": find(r, "of which commentary"),
        "flow_erratum": find(r, "of which erratum"),
        "flow_other_class": find(r, "of which other"),
        "flow_not_research": find(r, "Excluded: not a research item"),
        "flow_research": find(r, "Research items"),
        "flow_no_file": find(r, "No main text"),
        "flow_held": find(r, "Research items with the article held"),
        "flow_held_pdf": find(r, "with an article PDF"),
        "flow_held_xml": find(r, "with the publisher's full-text XML"),
    }
    k["flow_screen_excluded"] = k["flow_before_window"] + k["flow_not_journal_item"] + k["flow_not_research"]
    if k["flow_items"] - k["flow_screen_excluded"] != k["flow_research"]:
        raise SystemExit("the records excluded at screening do not add up to the research articles")
    s = T1.stages_by_year(a)
    tot = s.groupby("stage").n.sum()
    by_j = s.groupby(["stage", "journal"]).n.sum()
    if int(tot.get("Research articles", -1)) != k["flow_research"]:
        raise SystemExit("Table 1's research articles differ from census_tables.flow()'s research items")
    codes = [c.lower() for c, *_ in F.journals(a.cfg)]
    for j in codes:
        k[f"flow_research_{j}"] = int(by_j.get(("Research articles", j), 0))
    if "Scored by Pangram" in tot:
        k["flow_pangram"] = int(tot["Scored by Pangram"])
    if "In the distributional estimate" in tot:
        k["flow_estimate"] = int(tot["In the distributional estimate"])
    f = a.data / "paper/numbers/checked_counts.json"
    if f.exists():
        d = {x: v["value"] for x, v in json.loads(f.read_text(encoding="utf-8")).items()}
        k["flow_checked"] = int(d["checked_articles"])
        k["flow_checked_front"] = int(d["checked_front"])
        k["flow_checked_general_discussion"] = int(d["checked_general_discussion"])
        k["flow_no_check"] = k["flow_held"] - k["flow_checked"]
        # the reason of each, from the records and never from the count: an article failed only when its check ran
        # and neither of its parts matched its PDF; every other one is not checked yet, among them the PDFs that were
        # added last
        k["flow_check_failed"] = min(check_failed(a), k["flow_no_check"])
        k["flow_not_yet_checked"] = k["flow_no_check"] - k["flow_check_failed"]
        k["flow_waiting_cut"] = waiting_cut(a)
        for j in codes:
            k[f"flow_checked_{j}"] = int(d.get(f"checked_articles_{j}", 0))
    m = a.data / "data/markers/counts.parquet"
    if m.exists():
        import web_appendix_figure_f1 as D
        st = D.statements(a)
        dois = set(pd.read_parquet(m, columns=["doi"]).doi.astype(str).str.lower())
        k["flow_markers"] = int(st.doi.isin(dois).sum())
    # the checked articles that a measure does not cover: their texts passed the check after that measure was run
    for m_key in ("flow_estimate", "flow_markers"):
        if m_key in k and "flow_checked" in k:
            k[m_key + "_left_out"] = k["flow_checked"] - k[m_key]
    import web_appendix_figure_f1 as D
    st = D.statements(a)
    k["flow_searched"] = int(st.searched.sum())
    k["flow_states_writing"] = int(st.states.sum())
    return k


# ---- drawing

def measure(text, size):
    """The width of a text in points at the given size (Arial's metrics)."""
    from PIL import ImageFont
    f = ImageFont.truetype(FONT_FILE, 200)
    return f.getlength(text) * size / 200


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def n(v):
    return f"{v:,}"


class Svg:
    def __init__(self):
        self.parts = []

    def box(self, gid, x, y, w, lines, fill, stroke, bold_first=True, pad=5.0):
        """A box whose height follows its lines; returns (x, y, w, h)."""
        lh = SIZE * 1.3
        h = pad * 2 + TITLE * 1.25 + lh * (len(lines) - 1)
        self.parts.append(f'<g id="{gid}"><rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="2" '
                          f'fill="{fill}" stroke="{stroke}" stroke-width="0.6"/>')
        ty = y + pad + TITLE
        for i, t in enumerate(lines):
            size, weight = (TITLE, "bold") if (i == 0 and bold_first) else (SIZE, "normal")
            if measure(t, size) > w - 2 * pad + 0.5:
                raise SystemExit(f"label wider than its box ({gid}): {t!r}")
            self.parts.append(f'<text x="{x + w / 2:.2f}" y="{ty:.2f}" font-family="{FONT}" font-size="{size}" '
                              f'font-weight="{weight}" fill="{INK}" text-anchor="middle">{esc(t)}</text>')
            ty += (TITLE * 1.25) if i == 0 else lh
        self.parts.append("</g>")
        return x, y, w, h

    def arrow(self, gid, x1, y1, x2, y2, heavy=True):
        sw = 0.9 if heavy else 0.6
        self.parts.append(f'<g id="{gid}"><line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                          f'stroke="{LINE}" stroke-width="{sw}" marker-end="url(#head)"/></g>')

    def polyline(self, gid, pts, heavy=True):
        sw = 0.9 if heavy else 0.6
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.parts.append(f'<g id="{gid}"><polyline points="{p}" fill="none" stroke="{LINE}" stroke-width="{sw}" '
                          f'marker-end="url(#head)"/></g>')

    def text(self, svg_h):
        head = ('<defs><marker id="head" viewBox="0 0 6 6" refX="5.5" refY="3" markerWidth="5" markerHeight="5" '
                f'orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="{LINE}"/></marker></defs>')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_MM}mm" height="{svg_h / PT_PER_MM:.2f}mm" '
                f'viewBox="0 0 {W:.2f} {svg_h:.2f}"><rect width="100%" height="100%" fill="#ffffff"/>{head}'
                + "".join(self.parts) + "</svg>")


def journal_line(k, stem, cfg):
    names = {j["code"].lower(): F.journal_label(j) for j in cfg["journals"]}
    short = {"mksc": "Mktg. Sci."}
    return ", ".join(f"{short.get(j, names[j])} {n(k[f'{stem}_{j}'])}" for j in names if f"{stem}_{j}" in k)


def excluded_lines(k):
    """The box of articles not checked: its title, then each reason with its count. Of the articles not
    checked, those whose PDF was added late are said apart (never more than the articles not checked)."""
    late = min(int(k.get("flow_waiting_cut", 0)), int(k.get("flow_not_yet_checked", 0)))
    return ([f"Full-text articles excluded, with reasons (n = {n(k['flow_no_check'])})"]
            + ([f"PDF added late, not yet checked (n = {n(late)})"] if late else [])
            + ([f"Full text not yet checked (n = {n(k['flow_not_yet_checked'] - late)})"]
               if k.get("flow_not_yet_checked", 0) > late else [])
            + ([f"Text did not match the PDF (n = {n(k['flow_check_failed'])})"]
               if k.get("flow_check_failed") else []))


def draw(k, cfg, simple=False):
    """The flow chart as SVG text. simple: a shorter version for choosing, without the articles by journal, without
    the statements of AI use, and with one line under the included articles."""
    s = Svg()
    margin = 8.0
    gap_x = 14.0
    side_w = 186.0
    main_w = W - 2 * margin - gap_x - side_w
    mx, sx = margin, margin + main_w + gap_x
    vgap = 13.0
    y = margin
    # the box wording of the PRISMA 2009 flow diagram (Moher, Liberati, Tetzlaff and Altman 2009), which published
    # meta-analyses copy: records identified, duplicates removed, records screened, records excluded, full-text
    # articles assessed for eligibility, full-text articles excluded with reasons, studies included
    steps = [
        ("n:identified", [f"Records identified through Crossref and OpenAlex (n = {n(k['flow_records_found'])})"],
         ("x:duplicates", ["Duplicate records removed", f"(n = {n(k['flow_duplicates'])})"])),
        ("n:screened", [f"Records screened (n = {n(k['flow_items'])})"],
         ("x:screened", [f"Records excluded (n = {n(k['flow_screen_excluded'])})",
                         f"Online before January 1, 2019 (n = {n(k['flow_before_window'])})",
                         f"Not a research article (n = {n(k['flow_not_research'])})",
                         f"SSRN records (n = {n(k['flow_not_journal_item'])})"])),
        ("n:sought", [f"Full-text articles sought for retrieval (n = {n(k['flow_research'])})",
                      journal_line(k, "flow_research", cfg)],
         ("x:notretrieved", ["Full-text articles not retrieved", f"(n = {n(k['flow_no_file'])})"])
         if k.get("flow_no_file") else None),
        ("n:held", [f"Full-text articles assessed for eligibility (n = {n(k['flow_held'])})",
                    f"PDF {n(k['flow_held_pdf'])}; publisher XML without a PDF {n(k['flow_held_xml'])}"],
         ("x:nocheck", excluded_lines(k)) if k.get("flow_no_check") else None),
    ]
    if simple:
        steps[2] = (steps[2][0], steps[2][1][:1], steps[2][2])
    if "flow_checked" in k and simple:
        steps.append(("n:checked", [f"Articles included (n = {n(k['flow_checked'])})",
                                    "abstract, introduction and background, and general", "discussion, checked against the PDF"], None))
    elif "flow_checked" in k:
        steps.append(("n:checked", [f"Articles included (n = {n(k['flow_checked'])})",
                                    "Each part checked against the PDF: abstract, introduction",
                                    f"and background {n(k['flow_checked_front'])}, "
                                    f"general discussion {n(k['flow_checked_general_discussion'])}",
                                    journal_line(k, "flow_checked", cfg)], None))
    prev = None
    geo = {}
    statements = ["Statements of AI use", f"{n(k['flow_searched'])} full texts searched",
                  "from the first page to the last;", f"{n(k['flow_states_writing'])} state AI use for writing"]
    for gid, lines, side in steps:
        bx = s.box(gid, mx, y, main_w, lines, MAIN_FILL, LINE)
        geo[gid] = bx
        if prev:
            s.arrow(f"e:{prev[0]}-{gid}", mx + main_w / 2, prev[1][1] + prev[1][3], mx + main_w / 2, y - 0.8)
        h = bx[3]
        if side:
            sb = s.box(side[0], sx, y, side_w, side[1], "#ffffff", EXCL_LINE)
            mid = y + min(bx[3], sb[3]) / 2
            s.arrow(f"e:{gid}-{side[0]}", mx + main_w, mid, sx - 0.8, mid, heavy=False)
            h = max(h, sb[3])
        if gid == "n:checked" and not simple:
            # the statements: searched in the whole file, so fed from the full texts obtained, placed
            # in the free right-hand column beside the checked texts, joined by one elbow through the column gap
            st = s.box("n:statements", sx, y, side_w, statements, ACCENT_FILL, ACCENT_LINE)
            held = geo["n:held"]
            y0 = held[1] + held[3] * 0.8
            xe = mx + main_w + gap_x / 2
            ym = y + st[3] / 2
            s.polyline("e:held-statements", [(mx + main_w, y0), (xe, y0), (xe, ym), (sx - 0.8, ym)])
            h = max(h, st[3])
        prev = (gid, (bx[0], y, bx[2], bx[3]))
        y += h + vgap
    # the three measures, side by side, each fed from the checked texts
    y += 6
    measures = [
        ("n:pangram", ["Pangram 4.1", f"{n(k.get('flow_pangram', 0))} articles scored: all of JCR",
                       "and JCP, most of JMR, JM and Mktg. Sci.,", "part of JAMS and IJRM"]),
        ("n:estimate", ["Distributional estimate", f"{n(k.get('flow_estimate', 0))} articles",
                        "sentences of the abstract, introduction", "and background, by half-year"]),
        ("n:markers", ["Linguistic markers", f"{n(k.get('flow_markers', 0))} articles",
                       "rates of each marker", "per million words"]),
    ]
    if "flow_checked" not in k and not simple:   # no checked texts yet: the statements join the row
        measures.append(("n:statements", statements))
    cols = len(measures)
    m_gap = 8.0
    m_w = (W - 2 * margin - (cols - 1) * m_gap) / cols
    last_bottom = prev[1][1] + prev[1][3]
    bus = y - 9
    centers = [margin + i * (m_w + m_gap) + m_w / 2 for i in range(cols)]
    s.parts.append(f'<g id="e:branch"><line x1="{mx + main_w / 2:.2f}" y1="{last_bottom:.2f}" x2="{mx + main_w / 2:.2f}" '
                   f'y2="{bus:.2f}" stroke="{LINE}" stroke-width="0.9"/><line x1="{centers[0]:.2f}" y1="{bus:.2f}" '
                   f'x2="{centers[-1]:.2f}" y2="{bus:.2f}" stroke="{LINE}" stroke-width="0.9"/>'
                   f'<circle cx="{mx + main_w / 2:.2f}" cy="{bus:.2f}" r="1.1" fill="{LINE}"/></g>')
    hs = []
    for i, (gid, lines) in enumerate(measures):
        x = margin + i * (m_w + m_gap)
        hs.append(s.box(gid, x, y, m_w, lines, ACCENT_FILL, ACCENT_LINE)[3])
        s.arrow(f"e:branch-{gid}", centers[i], bus, centers[i], y - 0.8)
    return s.text(y + max(hs) + margin)


def write(a, k, stem, simple):
    d = a.out / "paper" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    svg = d / f"{stem}.svg"
    svg.write_text(draw(k, a.cfg, simple=simple), encoding="utf-8")
    if RENDER.exists():
        # the PNG at 600 dpi: the SVG is 96 px to the inch, so 6.25 times its size
        r = subprocess.run([sys.executable, "-I", str(RENDER), str(svg), "6.25"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("render_svg.py failed: " + r.stderr[-500:])
    else:   # without the renderer the figure is the SVG alone, which any browser opens and prints to PDF
        print(f"wrote {svg}; no renderer for the PDF and PNG")


def main(argv=None):
    a = F.args(argv, __doc__)
    k = F.values(a, "flow_chart_counts", counts)
    write(a, k, "web_appendix_figure_a1", simple=True)   # the steps, without the articles by journal and the statements box
    F.write_numbers(a.out, "web_appendix_figure_a1", SCRIPT, k)
    return k


if __name__ == "__main__":
    main()
