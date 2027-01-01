"""Build the final report (Word). Every result is read from results/ and data/, not typed by hand.

Usage: python src/build_final_report.py     (then open in Word and update fields for the table of contents)
"""
import json
import re

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from common import RESULTS, ROOT, STUDENT_NO, class_weights

# ------------------------------------------------------------------ numbers
F = RESULTS / "final"
FIG, FIG0 = F / "figures", RESULTS / "figures"
J = lambda p: json.loads(p.read_text())
E = {s: J(F / f"eval_{s}.json") for s in ("val", "test", "official_test")}
O, EA, CFG, EX, RI = (E["official_test"], J(F / "error_analysis.json"), J(F / "config.json"), J(F / "report_extras.json"),
                      J(F / "rf_importance.json"))
LEAK = J(RESULTS / "leakage_check.json")
T = {"rf": "Random Forest", "cnn_a": "CNN-A (post)", "cnn_b": "CNN-B (Siamese)"}
S = O["summary"]
m3 = lambda x: f"{x:.3f}"
sg = lambda x: f"{x:+.3f}".replace("-", "−")
pct = lambda x: f"{100 * x:.1f}%"
ms = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}"
mf1 = lambda t, s="official_test": E[s]["summary"][t]["macro_f1"]["mean"]
meta = {s: pd.read_csv(ROOT / "data" / CFG["crops"] / f"{s}.csv") for s in ("train", "val", "test", "official_test")}
tune = {c: [J(RESULTS / "tuning" / f"{c}_{m}" / "config.json")["best_val_macro_f1"] for m in ("post", "siamese")]
        for c in ("base", "lr1e-4", "sqrt", "ctx", "ctx_sqrt", "ctx_sqrt_ep10")}
rf_t = {(r["leaf"], str(r["max_features"]), r["data"]): r["val_macro_f1"] for r in J(RESULTS / "tuning" / "tuning_rf.json")}
rf_c, tta = J(RESULTS / "tuning" / "tuning_rf_ctx.json"), J(RESULTS / "tuning" / "tuning_tta.json")
prelim = {t: J(RESULTS / k / "metrics_test.json")["macro_f1"] for t, k in
          (("rf", "rf"), ("cnn_a", "cnn_a_post"), ("cnn_b", "cnn_b_siamese"))}
W = np.sqrt(class_weights(meta["train"].label.to_numpy()))
sec_ep = {t: np.mean([pd.read_csv(F / f"{t}_seed{s}" / "history.csv").sec[1:].mean() for s in CFG["seeds"]]) for t in ("cnn_a", "cnn_b")}
best_ep = [int(pd.read_csv(F / f"{t}_seed{s}" / "history.csv").val_macro_f1.idxmax()) + 1 for t in ("cnn_a", "cnn_b") for s in CFG["seeds"]]
b_o, b_t, b_v = O["b_minus_a"], E["test"]["b_minus_a"], E["val"]["b_minus_a"]
assert all(x > 0 for x in b_o["per_seed"] + b_v["per_seed"]) and all(x < 0 for x in b_t["per_seed"])   # claims made below
mex = {t: S[t]["per_disaster"]["mexico-earthquake"] for t in T}
trd = meta["train"].groupby("disaster").label
eb, ea, er = EA["cnn_b_errors"], EA["cnn_a_errors"], EA["rf_errors"]

# ------------------------------------------------------------------ document helpers
FONT, NAVY = "Times New Roman", RGBColor(0x14, 0x2E, 0x57)
doc = Document()
st = doc.styles


def fix_font(style, size, bold=None, color=None, italic=None):
    s = st[style]
    s.font.name, s.font.size = FONT, Pt(size)
    rf_ = s.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(rf_.attrib):
        del rf_.attrib[a]
    for a in ("ascii", "hAnsi", "cs", "eastAsia"):
        rf_.set(qn(f"w:{a}"), FONT)
    if bold is not None:
        s.font.bold = bold
    if italic is not None:
        s.font.italic = italic
    if color is not None:
        s.font.color.rgb = color
    return s.paragraph_format


pf = fix_font("Normal", 12)
pf.space_after, pf.line_spacing = Pt(8), 1.15
for n, z, b, a in (("Heading 1", 16, 20, 8), ("Heading 2", 13, 14, 5), ("Heading 3", 12, 10, 4)):
    pf = fix_font(n, z, True, NAVY, False)
    pf.space_before, pf.space_after, pf.keep_with_next, pf.line_spacing = Pt(b), Pt(a), True, 1.0
pf = fix_font("Caption", 10, False, RGBColor(0x33, 0x33, 0x33), False)
pf.line_spacing = 1.0
pf = fix_font("List Bullet", 12)
pf.space_after = Pt(4)
for n, ind in (("TOC 1", 0), ("TOC 2", 0.6), ("table of figures", 0)):
    s = st.add_style(n, 1)
    s.base_style = st["Normal"]
    pf = fix_font(n, 11.5 if n != "table of figures" else 11, n == "TOC 1")
    pf.space_after, pf.line_spacing, pf.left_indent = Pt(1.5 if n[0] == "T" else 4), 1.0, Cm(ind)
    pf.tab_stops.add_tab_stop(Cm(16), 2, 1)              # right aligned, dotted leader

s = st.add_style("Front Heading", 1)
s.base_style = st["Normal"]
pf = fix_font("Front Heading", 16, True, NAVY)
pf.space_after, pf.keep_with_next, pf.line_spacing = Pt(8), True, 1.0
s = st.add_style("Figure Note", 1)
s.base_style = st["Caption"]
pf = fix_font("Figure Note", 10, False, RGBColor(0x33, 0x33, 0x33), False)
pf.space_before, pf.space_after = Pt(0), Pt(14)


def FH(text, new_page=False):
    p = doc.add_paragraph(text, style="Front Heading")
    p.paragraph_format.page_break_before = new_page


# figure/table numbers are assigned on first pass so the text can refer to later displays
ORDER = {"Figure": ["samples", "dist", "pipeline", "arch", "curves", "perclass", "disaster", "confusion", "gallery", "gradcam"],
         "Table": ["split", "hyper", "tuning", "results", "pr", "delta", "perdis", "changes"]}
NUM = {f"{k[0].lower()}:{n}": f"{k} {i}" for k, v in ORDER.items() for i, n in enumerate(v, 1)}
used = []


def runs(p, text, size=None):
    """**bold**, ~italic~, ‹subscript›, {f:key} / {t:key} cross references."""
    text = re.sub(r"\{([ft]:\w+)\}", lambda m: NUM[m[1]].replace(" ", "\u00a0"), text)
    for part in re.split(r"(\*\*.+?\*\*|~.+?~|‹.+?›)", text):
        if not part:
            continue
        if part[0] == "‹":
            r = p.add_run(part[1:-1])
            r.italic = r.font.subscript = True
            continue
        r = p.add_run(part.strip("*~") if part[0] in "*~" else part)
        r.bold = True if part.startswith("**") else None
        r.italic = True if part.startswith("~") else None
        if size:
            r.font.size = Pt(size)
    return p


def P(text, align=AL.JUSTIFY):
    p = runs(doc.add_paragraph(), text)
    p.alignment = align
    return p


def B(text):
    p = runs(doc.add_paragraph(style="List Bullet"), text)
    p.alignment = AL.JUSTIFY


H1_COUNT = [0, 0]


def H(text, lvl=1, num=True):
    if num and lvl == 1:
        H1_COUNT[:] = [H1_COUNT[0] + 1, 0]
        text = f"{H1_COUNT[0]}. {text}"
    elif num and lvl == 2:
        H1_COUNT[1] += 1
        text = f"{H1_COUNT[0]}.{H1_COUNT[1]} {text}"
    return doc.add_heading(text, lvl)


def field(p, code, result="", bold=None):
    for typ in ("begin", "instr", "separate", "text", "end"):
        r = p.add_run()
        r.bold = bold
        if typ == "instr":
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = f" {code} "
        elif typ == "text":
            r.text = result
            continue
        else:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), typ)
        r._r.append(e)


def caption(kind, key, text, above):
    label, n = NUM[f"{kind[0].lower()}:{key}"].split()
    assert ORDER[kind][len([u for u in used if u.startswith(kind)])] == key, key
    used.append(f"{kind}:{key}")
    p = doc.add_paragraph(style="Caption")
    p.add_run(f"{label} ").bold = True
    field(p, f"SEQ {label} \\* ARABIC", n, bold=True)
    p.add_run(". ").bold = True
    first, _, rest = (text, "", "") if above else text.partition(" || ")
    runs(p, first)
    p.alignment = AL.LEFT if above else AL.JUSTIFY
    p.paragraph_format.keep_with_next = above
    p.paragraph_format.space_before = Pt(8 if above else 2)
    p.paragraph_format.space_after = Pt(4 if above else 14)
    if rest:
        p.paragraph_format.keep_with_next, p.paragraph_format.space_after = True, Pt(1)
        runs(doc.add_paragraph(style="Figure Note"), rest).alignment = AL.JUSTIFY


def fig(path, key, text, alt, w=15.8):
    p = doc.add_paragraph()
    p.alignment = AL.CENTER
    p.paragraph_format.keep_with_next, p.paragraph_format.space_after, p.paragraph_format.space_before = True, Pt(4), Pt(6)
    pic = p.add_run().add_picture(str(path), width=Cm(w))
    pic._inline.docPr.set("descr", alt)
    caption("Figure", key, text, above=False)


def table(rows, widths, key, text, bold=(), note=None, left=(0,), size=10):
    """Academic three-rule table."""
    caption("Table", key, text, above=True)
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.autofit, t.alignment = False, 1
    for i, r in enumerate(rows):
        trp = t.rows[i]._tr.get_or_add_trPr()
        trp.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trp.append(OxmlElement("w:tblHeader"))
        for j, c in enumerate(r):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            cell.vertical_alignment = 1
            p = cell.paragraphs[0]
            q = p.paragraph_format
            q.space_before, q.space_after, q.line_spacing = Pt(2.5), Pt(2.5), 1.0
            q.keep_with_next = i < len(rows) - 1 or note is not None
            p.alignment = AL.LEFT if j in left else AL.CENTER
            runs(p, str(c), size)
            if i == 0 or i in bold:
                for x in p.runs:
                    x.bold = True
            edges = ([("top", 12), ("bottom", 6)] if i == 0 else []) + ([("bottom", 12)] if i == len(rows) - 1 else [])
            if edges:
                b = OxmlElement("w:tcBorders")
                for side, sz in edges:
                    e = OxmlElement(f"w:{side}")
                    for k, v in (("val", "single"), ("sz", str(sz)), ("space", "0"), ("color", "222222")):
                        e.set(qn(f"w:{k}"), v)
                    b.append(e)
                cell._tc.get_or_add_tcPr().append(b)
    p = doc.add_paragraph()
    p.paragraph_format.space_after, p.paragraph_format.space_before = Pt(12), Pt(3)
    p.paragraph_format.line_spacing = 1.0
    if note:
        runs(p, note, 9.5)
    else:
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = Pt(8)


M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
mr = lambda s, plain=False: (f'<m:r>{"<m:rPr><m:sty m:val=%sp%s/></m:rPr>" % (chr(34), chr(34)) if plain else ""}'
                             f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{s}</m:t></m:r>')
sub = lambda a, b: f"<m:sSub><m:e>{a}</m:e><m:sub>{b}</m:sub></m:sSub>"
frac = lambda a, b: f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"
sqrt = lambda a: f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{a}</m:e></m:rad>'
summ = lambda lo, hi, e: (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>{"" if hi else "<m:supHide m:val=%s1%s/>" % (chr(34), chr(34))}'
                          f'</m:naryPr><m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{e}</m:e></m:nary>')
eqn = [0]


def EQ(xml):
    """Display equation with a right-aligned number (Word's native "#(n)" layout)."""
    eqn[0] += 1
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    ns = f'xmlns:m="{M}" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    p._p.append(parse_xml(f'<m:oMathPara {ns}><m:oMath><m:eqArr><m:eqArrPr><m:maxDist m:val="1"/></m:eqArrPr><m:e>{xml}{mr("#")}'
                          f'<m:d><m:e>{mr(str(eqn[0]), True)}</m:e></m:d></m:e></m:eqArr></m:oMath></m:oMathPara>'))


def page_setup(s):
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)


def footer(s, fmt, start):
    s.footer.is_linked_to_previous = False
    p = s.footer.paragraphs[0]
    p.alignment = AL.CENTER
    field(p, "PAGE", "1")
    n = OxmlElement("w:pgNumType")
    n.set(qn("w:fmt"), fmt), n.set(qn("w:start"), str(start))
    s._sectPr.append(n)


# ------------------------------------------------------------------ cover
page_setup(doc.sections[0])


def cover(text, size, bold=True, before=0, after=6):
    p = doc.add_paragraph()
    p.alignment = AL.CENTER
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
    r = p.add_run(text)
    r.bold, r.font.size = bold, Pt(size)
    return p


cover("ANKARA UNIVERSITY", 18, after=8)
cover("FACULTY OF ENGINEERING", 15, after=8)
cover("DEPARTMENT OF COMPUTER ENGINEERING", 15, after=0)
cover("COM4573 ARTIFICIAL NEURAL NETWORKS", 15, before=38, after=8)
cover("2026-2027 Fall", 14, bold=False, after=8)
cover("Term Project – Final Report", 15, after=24)
p = cover("", 12, after=26)
p.add_run().add_picture(str(RESULTS / "report_assets" / "ankara_logo.png"), width=Cm(5.7))._inline.docPr.set("descr", "Ankara University logo")
TITLE = ("Post-Disaster Building Damage Classification from Pre- and Post-Event Satellite Images "
         "Using CNNs and Random Forest")
cover("Post-Disaster Building Damage Classification\nfrom Pre- and Post-Event Satellite Images\nUsing CNNs and Random Forest", 18, after=44).paragraph_format.line_spacing = 1.4
cover("Muhammet Selman ŞİMŞEK", 14, after=4)
cover(STUDENT_NO, 14, bold=False, after=36)
cover("December 2026", 13, bold=False, after=0)

# ------------------------------------------------------------------ front matter
s2 = doc.add_section(WD_SECTION.NEW_PAGE)
footer(s2, "lowerRoman", 1)
FH("Abstract")
P(f"After a disaster, response teams need to know quickly which buildings are damaged, but ground surveys are slow and dangerous. This project "
  f"classifies individual buildings in satellite images into four levels: no damage, minor, major and destroyed. It asks whether "
  f"a neural network benefits from seeing the pre-disaster image in addition to the post-disaster image. Three models are compared on identical "
  f"splits of the public xBD dataset: a ResNet-18 that sees only the post-disaster crop (CNN-A), a Siamese ResNet-18 that compares both crops "
  f"(CNN-B), and a Random Forest trained on hand-crafted colour and texture features. The data are split by image tile, all settings are "
  f"selected on validation data, and each model is trained with three random seeds. The frozen models are then evaluated once on the official xBD "
  f"test set, which contains {O['n']:,} buildings and was not used before.")
P(f"CNN-B reaches a macro-F1 of {m3(mf1('cnn_b'))} and CNN-A {m3(mf1('cnn_a'))}, compared with {m3(mf1('rf'))} for the Random Forest and "
  f"{m3(O['majority']['macro_f1'])} for a majority-class reference. The pre-disaster image therefore changes macro-F1 by only {sg(b_o['mean'])}, and "
  f"on the internal test set the difference has the opposite sign ({sg(b_t['mean'])}). Together, crop size and class weighting had a larger effect on validation than the second image. "
  f"Most errors occur between neighbouring damage levels. Damage from the Mexico earthquake, which is almost absent from the training data, "
  f"is not detected at all, so the models should not be used for earthquakes.")
P("**Keywords:** building damage assessment, satellite imagery, convolutional neural networks, Siamese networks, Random Forest, xBD")

FH("Table of Contents", True)
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "Update fields in Word to show the contents.")
FH("List of Figures", True)
field(doc.add_paragraph(), 'TOC \\h \\z \\c "Figure"', "Update fields.")
doc.add_paragraph().paragraph_format.space_after = Pt(6)
FH("List of Tables")
field(doc.add_paragraph(), 'TOC \\h \\z \\c "Table"', "Update fields.")

# ------------------------------------------------------------------ 1 introduction
s3 = doc.add_section(WD_SECTION.NEW_PAGE)
footer(s3, "decimal", 1)
H("Introduction")
H("Motivation", 2)
P("In the first days after a disaster, search-and-rescue and aid planning depend on knowing where buildings have been damaged and how badly. "
  "Ground surveys provide this information, but they are slow and put the surveyors at risk. Satellite images cover large areas soon after an event, "
  "and a model that reads them automatically could direct teams to the worst-affected streets first. The February 2023 Kahramanmaraş earthquakes "
  "were the personal motivation for this project.")
H("Problem definition", 2)
P("The task is supervised image classification with four ordered classes: 0 = no damage, 1 = minor damage, 2 = major damage and 3 = destroyed. "
  "The input is an image crop of one building, taken before and after a disaster, and the output is one damage level for that building. Building "
  "outlines come from the dataset annotations. Finding the buildings is therefore outside the scope of the project.")
H("Research questions", 2)
B("**RQ1.** Does a network that also sees the pre-disaster image (CNN-B) classify damage better than one that sees only the post-disaster image (CNN-A)?")
B("**RQ2.** How much do the CNNs gain over a conventional model, a Random Forest on hand-crafted change features?")
B("**RQ3.** Which damage levels, disasters and buildings cause the errors?")
P("The project proposal expected CNN-B to outperform CNN-A, especially for minor and major damage, and both CNNs to outperform the Random Forest. It "
  "also expected most errors between neighbouring damage levels. Section 6 returns to these expectations.")

# ------------------------------------------------------------------ 2 related work
H("Related Work")
P("**Dataset.** Gupta et al. [1] introduced xBD, which pairs pre- and post-event satellite images with building polygons and ordinal damage labels. It "
  "contains 850,736 building annotations over 45,362 km² of imagery and was the largest dataset of its kind at the time of publication. The authors point out that minor and major damage differ only in small visual details. The xView2 "
  "challenge data used in this project are based on it.")
P("**With or without the pre-disaster image.** Xu et al. [2] studied a question close to RQ1 on images of the 2010 Haiti earthquake, with two classes (damaged or not). A model that sees only the post-disaster image reached an AUC of 0.803. "
  "Stacking both images into one input did not improve on this (0.801), while a two-branch model that subtracts the features of the two images reached 0.830. A two-branch model that concatenates the features lies in between (0.812). They also report that AUC on the Mexico earthquake falls from 0.79 to 0.62 when a model is trained on Haiti "
  "instead of Mexico, which shows how hard transfer to a new event is.")
P("**Damage assessment on xBD.** Weber and Kané [3] feed the pre- and post-disaster images through a ResNet-50 with shared weights and fuse the features before segmentation. Together with smaller image crops and class weights this improved clearly on the xBD baseline. RescueNet [4] segments buildings and "
  "grades their damage in one network. BDANet [5] first locates buildings with a U-Net and then feeds both images into a two-branch network with "
  "cross-directional attention. Bouchard et al. [6] separate localization from damage classification and study transfer learning when few labels are available.")
P("**Siamese networks.** A Siamese network applies the same weights to two inputs and compares the resulting features. Caye Daudt et al. [7] used this idea "
  "for change detection in pairs of satellite images, which is close to the design of CNN-B.")
P("**Position of this project.** Many of these systems solve localization and damage grading together and are scored on pixels, so their results are not directly comparable "
  "with the per-building scores reported here. This project does not aim for a new state of the art. It isolates one design decision, the use of the "
  "pre-disaster image, by keeping the backbone, classifier head, data and training settings the same.")

# ------------------------------------------------------------------ 3 data
H("Dataset")
H("Source and filtering", 2)
P("The xView2 Challenge training set contains 2,799 pairs of 1024 × 1024 RGB tiles from 10 disasters: hurricanes, floods, wildfires, a tsunami, a volcanic eruption "
  "and an earthquake. Each building has a polygon and a damage label. Buildings labelled “un-classified” and polygons smaller than 50 px² are "
  "removed. {f:samples} shows examples of each class.")
fig(F / "figures" / "rep_samples.png", "samples", "Randomly drawn training crops for each damage level, before (pre) and after (post) the disaster. || Black areas lie outside the image tile. "
    "Some labels are hard to confirm from above, for example the major-damage buildings from Hurricane Harvey.",
    "Grid of pre- and post-disaster building crops for the four damage levels.", 12.4)
H("Data split", 2)
P("The tiles are divided into 70% training, 15% validation and 15% internal test data, stratified by disaster, with a fixed seed of 42. The split is made by tile and not by building, "
  "because neighbouring buildings in one tile share lighting, sensor and damage pattern. A split by building would place near-duplicates in training and test. "
  "The official xView2 test archive (933 tiles from the same disasters) received the same filtering and was kept aside for one final evaluation. {t:split} lists the resulting partitions.")
rows = [["Partition", "Tiles", "Buildings", "No damage", "Minor", "Major", "Destroyed"]]
for s, n in (("train", "Training"), ("val", "Validation"), ("test", "Internal test"), ("official_test", "Official test")):
    c = np.bincount(meta[s].label, minlength=4)
    rows.append([n, f"{meta[s].tile.nunique():,}", f"{len(meta[s]):,}"] + [f"{v:,} ({100 * v / c.sum():.1f}%)" for v in c])
table(rows, [2.4, 1.2, 1.9, 2.9, 2.5, 2.5, 2.4], "split", "Partitions after filtering.", size=9.5,
      note="Only tiles that contain at least one valid building are counted.")
H("Class imbalance", 2)
share = (meta["train"].label == 0).mean()
P(f"About {100 * share:.0f}% of the training buildings are undamaged, so a model that always answers “no damage” already looks accurate. The class mix also differs strongly between "
  f"disasters ({{f:dist}}). In Hurricane Matthew most buildings are damaged. In the Mexico earthquake only {int((trd.get_group('mexico-earthquake') > 0).sum())} of "
  f"{len(trd.get_group('mexico-earthquake')):,} training buildings are. This affects the choice of metric (Section 4.6) and explains a major failure of the models (Section 5.5).")
fig(FIG0 / "fig2_class_distribution.png", "dist", "Share of each damage level per disaster in the training split. || n = number of buildings.",
    "Stacked bars of damage level shares for ten disasters.", 13.8)

# ------------------------------------------------------------------ 4 method
H("Methodology")
P("{f:pipeline} summarises the experiment. All decisions were made on validation data, the settings were then frozen, and only after that were the final models trained and tested.")
fig(FIG / "rep_pipeline.png", "pipeline", "Overview of the experiment. || The three models use the same buildings, splits and metrics.", "Flow diagram from xBD tiles to the official test.", 14.5)
H("Preprocessing", 2)
B("**Paired crops.** Each building is cut with the same square window from the pre- and post-disaster tile and resized to 128 × 128 pixels. The window extends the bounding box of the polygon by "
  "75% on each side, with a minimum side of 48 px, so that the surroundings are visible.")
B("**Normalization.** CNN inputs are normalized with the fixed ImageNet mean and standard deviation, which match the pretrained backbone.")
B("**Augmentation.** Random flips and 90° rotations are applied to training crops only, and identically to both images of a pair. Satellite images have no natural “up” direction, so these changes do not alter the label.")
H("Preventing data leakage", 2)
mx5 = max(v["within_5m_of_a_train_building"] for v in LEAK.values())
P(f"Nothing is fitted on validation or test data: class weights come from the training labels, and normalization uses constants. Tiles could still overlap on the ground, "
  f"so the geographic coordinates of all buildings were compared as well. No validation or test building lies within 3 m of a training building, and fewer than {100 * np.ceil(mx5 * 1000) / 1000:.1f}% lie within 5 m. "
  f"The median distance to the nearest training building is {min(v['median_m'] for v in LEAK.values()):.0f}–{max(v['median_m'] for v in LEAK.values()):.0f} m.")
H("Neural network configurations", 2)
P("Both networks use a ResNet-18 [8] pretrained on ImageNet [9]. Residual connections make a network of this depth easy to optimise, and pretraining reduces the amount of labelled data needed. "
  "ResNet-18 is small enough to train three seeds of both networks on one laptop GPU. {f:arch} shows the two configurations.")
B("**CNN-A (post only).** The post-disaster crop passes through the backbone. Global average pooling yields a 512-dimensional vector, followed by a dense layer with 256 ReLU units, "
  "dropout of 0.3 and a softmax over the four classes. The network has 11.31 million parameters.")
B("**CNN-B (Siamese).** The same backbone, with shared weights, encodes both crops. The head receives the pre features, the post features and their absolute difference, so it can use both the "
  "appearance after the disaster and the change. It has 11.57 million parameters. The extra 0.26 million come only from the wider input of the first dense layer.")
P("Because everything else is equal, a difference in performance can be attributed to the pre-disaster image and the layers needed to use it.")
fig(FIG / "rep_architectures.png", "arch", "The two network configurations. || The backbone, the size of the hidden layer and the training settings are identical.",
    "Block diagrams of CNN-A with one ResNet-18 branch and CNN-B with two weight-sharing branches.", 15.0)
H("Training", 2)
P("To counter the class imbalance, the cross-entropy loss is weighted. The weight of class ~k~ is the square root of the usual balanced weight:")
EQ(sub(mr("w"), mr("k")) + mr(" = ") + sqrt(frac(mr("N"), mr("K ") + sub(mr("n"), mr("k")))))
P(f"Here ~N~ is the number of training buildings, ~K~ = 4 the number of classes and ~n~‹k› the number of training buildings in class ~k~. The resulting weights are {W[0]:.2f}, {W[1]:.2f}, {W[2]:.2f} and {W[3]:.2f} "
  f"for no damage, minor, major and destroyed. For a batch of size ~B~ with labels ~y~‹i› and predicted probabilities ~p~, the loss is:")
wy = sub(mr("w"), sub(mr("y"), mr("i")))
EQ(mr("L = −") + frac(summ(mr("i=1"), mr("B"), wy + mr(" log", True) + mr(" ") + sub(mr("p"), mr("i, ") + sub(mr("y"), mr("i")))), summ(mr("i=1"), mr("B"), wy)))
P(f"The networks are trained with AdamW [10] and a cosine learning-rate schedule [11]. After each epoch, macro-F1 is measured on the validation set, and the best epoch is kept (epochs {min(best_ep)} to {max(best_ep)} in the final runs). "
  f"{{t:hyper}} lists all settings.")
table([["Setting", "CNN-A and CNN-B", "Random Forest"],
       ["Input", "128 × 128 × 3 crops (one or two)", "810 features per building"],
       ["Class weighting", "Square root of balanced weights", "Balanced weights"],
       ["Optimization", "AdamW, learning rate 3 × 10⁻⁴, weight decay 10⁻⁴, cosine schedule", "300 trees, at least 30 samples per leaf, 10% of the features per split"],
       ["Batch size / epochs", "64 / 6, best validation epoch kept", "–"],
       ["Regularization", "Dropout 0.3, flips and rotations", "Bootstrap sampling, leaf size"],
       ["Prediction", "Mean over 8 flips and rotations", "Mean over trees"],
       ["Random seeds", "42, 43, 44", "42, 43, 44"]],
      [3.4, 6.6, 6.0], "hyper", "Final settings of the models.", left=(0, 1, 2))
H("Baselines", 2)
P("**Random Forest [12].** Each building is described by 810 features taken from the same crops as the CNN inputs: the mean and standard deviation of each colour channel (18), colour histograms (144) and HOG descriptors "
  "of edge directions [13] (648). They describe the post-disaster image, the pre-disaster image (colour only) and the change between the two. The Random Forest therefore has access to the pre-disaster image, as CNN-B does.")
P("**Majority class.** This reference always predicts “no damage” and shows what can be reached without looking at the image.")
H("Evaluation", 2)
P("The main metric is macro-F1, the unweighted mean of the F1 scores of the four classes, where ~P~‹k› and ~R~‹k› are the precision and recall of class ~k~:")
EQ(sub(mr("F1"), mr("macro", True)) + mr(" = ") + frac(mr("1"), mr("K")) + summ(mr("k=1"), mr("K"), frac(mr("2 ") + sub(mr("P"), mr("k")) + mr(" ") + sub(mr("R"), mr("k")), sub(mr("P"), mr("k")) + mr(" + ") + sub(mr("R"), mr("k")))))
P(f"Every class counts equally, so ignoring the rare damage classes is penalised. Accuracy would hide this: the majority reference reaches {pct(O['majority']['accuracy'])} accuracy on the official test but only {m3(O['majority']['macro_f1'])} macro-F1. "
  f"Precision, recall, confusion matrices and results per disaster are reported as well. Results are given as mean ± standard deviation over the three seeds. The 95% confidence intervals come from 2,000 bootstrap "
  f"resamples of whole tiles, because buildings in the same tile are not independent.")

# ------------------------------------------------------------------ 5 results
H("Experiments and Results")
H("Model selection on validation data", 2)
P("Starting from the settings of the progress report, one setting was changed at a time, always for both CNNs, and the variants were ranked by their mean validation macro-F1 ({t:tuning}). "
  "Two changes helped, and their gains added up. A wider crop shows debris, water and neighbouring buildings around the target. Square-root class weights are milder than balanced weights and avoid pushing the "
  "network towards the rare classes. A lower learning rate and longer training did not help.")
lab = {"base": "Starting point: 25% margin, balanced weights, 6 epochs", "lr1e-4": "Learning rate 10⁻⁴", "sqrt": "Square-root class weights", "ctx": "75% margin",
       "ctx_sqrt": "75% margin and square-root weights (selected)", "ctx_sqrt_ep10": "Selected setting with 10 epochs"}
table([["Setting", "CNN-A", "CNN-B", "Mean"]] + [[lab[c], m3(v[0]), m3(v[1]), m3(np.mean(v))] for c, v in tune.items()],
      [8.8, 2.1, 2.1, 2.1], "tuning", "Validation macro-F1 of the CNN settings (one seed each, single view per building).", bold=(5,))
P(f"Averaging the predictions over eight flips and rotations of each building increased validation macro-F1 further, from {m3(tta['tta=False']['post'])} to {m3(tta['tta=True']['post'])} for CNN-A and from "
  f"{m3(tta['tta=False']['siamese'])} to {m3(tta['tta=True']['siamese'])} for CNN-B. It is used for both.")
P(f"The Random Forest was tuned with the same care. With at least 2 samples per leaf, as in the progress report, it predicted “no damage” far too often and reached {m3(rf_t[(2, 'sqrt', 'all')])}. Requiring 30 samples per leaf and "
  f"testing 10% of the features per split raised this to {m3(rf_c['crops'])}, and the wider crop to {m3(rf_c['crops_ctx'])}. The progress report attributed the weak baseline to the hand-crafted features. "
  f"That explanation was wrong for the most part: the leaf size was the main cause.")
fig(FIG / "final5_curves.png", "curves", "Training curves of the final CNNs, one line per seed. || Validation loss levels off after epoch 4 while training loss keeps falling, which suggests that longer training would mainly overfit. "
    "Training loss is weighted and measured with augmentation, validation loss is unweighted, so only their trends can be compared.", "Validation macro-F1 and loss per epoch for three seeds of both CNNs.", 14.6)
H("Overall performance", 2)
rows = [["Model", "Validation", "Internal test", "Official test", "95% CI (official)", "Accuracy (official)"],
        ["Majority class"] + [m3(E[s]["majority"]["macro_f1"]) for s in E] + ["–", pct(O["majority"]["accuracy"])]]
for t in T:
    ci = S[t]["macro_f1_ci95"]
    rows.append([T[t]] + [ms(E[s]["summary"][t]["macro_f1"]) for s in E] + [f"{ci[0]:.3f} to {ci[1]:.3f}", pct(S[t]["accuracy"]["mean"])])
P(f"{{t:results}} answers RQ2. On the official test both CNNs reach a macro-F1 of about 0.78, {mf1('cnn_a') - mf1('rf'):.2f} above the Random Forest, whose confidence interval does not overlap with theirs. "
  f"The standard deviation between seeds is at most {max(S[t]['macro_f1']['std'] for t in T):.3f}, so the gap is not a matter of random initialisation. The official test also confirms the internal test on new tiles.")
table(rows, [3.2, 2.7, 2.7, 2.7, 2.9, 2.0], "results", "Macro-F1 of all models (mean ± standard deviation over three seeds) and accuracy on the official test.", size=9.5)
P(f"Compared with the progress report, macro-F1 on the internal test rose from {m3(prelim['cnn_a'])} to {m3(mf1('cnn_a', 'test'))} for CNN-A, from {m3(prelim['cnn_b'])} to {m3(mf1('cnn_b', 'test'))} for CNN-B and from "
  f"{m3(prelim['rf'])} to {m3(mf1('rf', 'test'))} for the Random Forest. Combining the three seeds of a model by averaging their probabilities adds a little more on the official test: {m3(S['cnn_a']['ensemble']['macro_f1'])} for CNN-A and "
  f"{m3(S['cnn_b']['ensemble']['macro_f1'])} for CNN-B.")
H("Performance per damage level", 2)
P("Undamaged and destroyed buildings are recognised best ({f:perclass}, {t:pr}). Minor damage is the hardest class for every model. The CNNs improve on the Random Forest most clearly for destroyed buildings.")
fig(FIG / "final2_per_class.png", "perclass", "F1 score per damage level on the official test. || Mean over three seeds; error bars show the standard deviation.", "Grouped bars of F1 per class for three models.", 13.8)
rows = [["Model", "No damage", "Minor", "Major", "Destroyed"]]
for t in T:
    rows.append([T[t]] + [f"{x:.2f} / {y:.2f}" for x, y in zip(S[t]["precision"]["mean"], S[t]["recall"]["mean"])])
table(rows, [3.8, 3, 3, 3, 3], "pr", "Precision / recall per damage level on the official test (mean over three seeds).")
P(f"For a first screening it may be enough to separate damaged from undamaged buildings. If minor, major and destroyed are merged into “damaged”, CNN-B finds {pct(EX['cnn_b']['binary_recall'])} of the damaged buildings, and "
  f"{pct(EX['cnn_b']['binary_precision'])} of its alarms are correct. For the Random Forest the values are {pct(EX['rf']['binary_recall'])} and {pct(EX['rf']['binary_precision'])}.")
H("Effect of the pre-disaster image", 2)
P(f"RQ1 has a clear answer: the pre-disaster image makes almost no difference ({{t:delta}}). CNN-B is slightly better on validation and on the official test, and slightly worse on the internal test, for every seed in each case. "
  f"The confidence interval on the official test only just excludes zero. A difference that changes sign between two test sets from the same source is too small to matter in practice.")
rows = [["Partition", "Seed 42", "Seed 43", "Seed 44", "Mean", "95% CI"]]
for n, b in (("Validation", b_v), ("Internal test", b_t), ("Official test", b_o)):
    rows.append([n] + [sg(x) for x in b["per_seed"]] + [sg(b["mean"]), f"{sg(b['ci95'][0]) if abs(b['ci95'][0]) >= .0005 else '0.000'} to {sg(b['ci95'][1])}"])
table(rows, [3.2, 2.2, 2.2, 2.2, 2.2, 3.8], "delta", "Difference in macro-F1, CNN-B minus CNN-A.",
      note="On the official test the lower limit is slightly above zero (" + f"{b_o['ci95'][0]:.5f}" + ").")
P(f"The two networks also behave alike building by building. CNN-A and CNN-B assign the same class to {pct(EX['a_b_agreement'])} of the official test buildings. Two seeds of the same network agree on "
  f"{pct(min(EX[t]['seed_pair_agreement'] for t in ('cnn_a', 'cnn_b')))} to {pct(max(EX[t]['seed_pair_agreement'] for t in ('cnn_a', 'cnn_b')))}. Adding the pre-disaster image thus changes few more decisions than changing the random seed. "
  f"The price is training time: one epoch takes about {sec_ep['cnn_b']:.0f}\u00a0s instead of {sec_ep['cnn_a']:.0f}\u00a0s.")
H("Performance per disaster", 2)
P(f"Performance differs widely between disasters ({{f:disaster}}; exact values in Appendix A). The CNNs score higher than the Random Forest in every disaster. In the Mexico earthquake, however, all models fail. Of {mex['cnn_b']['n']:,} Mexico test buildings only "
  f"{mex['cnn_b']['n_damaged']} are damaged. On average CNN-A recognises {pct(mex['cnn_a']['damaged_recall'])} of them as damaged and CNN-B {pct(mex['cnn_b']['damaged_recall'])}. "
  f"With {int((trd.get_group('mexico-earthquake') > 0).sum())} damaged training examples among more than 21,000, the models learn that buildings in these images are intact. The high overall scores hide this failure.")
fig(FIG / "final4_per_disaster.png", "disaster", "Macro-F1 per disaster on the official test. || Mean over three seeds, computed over the damage levels that occur in the disaster. The values are lower than the overall score because "
    "a level that is rare within one disaster counts as much as a common one. Guatemala has only 29 buildings and should not be interpreted.", "Dot plot of macro-F1 for ten disasters and three models.", 13.4)
H("Error analysis", 2)
z = EA["cnn_b_macro_f1_by_size"]
P(f"**Neighbouring levels are confused most.** For CNN-B, {pct(eb['adjacent_share'])} of all errors are only one level off ({{f:confusion}}). The largest group is minor damage predicted as no damage, "
  f"which affects {pct(eb['minor_as_none'])} of the minor buildings.")
P(f"**Missed damage is more common than false alarms.** CNN-B calls {pct(eb['missed_damage_rate'])} of the damaged buildings undamaged, and {pct(eb['false_alarm_rate'])} of the undamaged buildings damaged. For the Random Forest the rates are "
  f"{pct(er['missed_damage_rate'])} and {pct(er['false_alarm_rate'])}. In rescue planning a missed building is usually the more serious error.")
P(f"**Small buildings are harder.** CNN-B reaches a macro-F1 of {m3(z[0])} for the smallest quarter of the buildings (below {EA['area_bins_px2'][0].split(chr(8211))[1]} px²), compared with {m3(z[2])} and {m3(z[3])} for the two largest quarters.")
fig(FIG / "final3_confusion.png", "confusion", "Confusion matrices on the official test. || Each row sums to 1; the predictions of the three seeds are pooled.", "Row-normalised confusion matrices of the three models.", 13.6)
P("{f:gallery} shows buildings that all three CNN-B seeds got wrong. In the second row, buildings from Hurricane Harvey are labelled as major damage although their roofs look intact. This is typical of floods, where the damage is inside the building. "
  "In the last row, buildings labelled “destroyed” look almost unchanged, which suggests label noise or damage that is invisible at this resolution. A better model alone would not remove such errors.")
fig(FIG / "final7_errors.png", "gallery", "Buildings misclassified by all three CNN-B seeds. || Randomly drawn from the official test for four common types of error.", "Pre and post crops of misclassified buildings.", 11.0)
H("What the models look at", 2)
post = RI["Post image: colour"]["share"] + RI["Post image: HOG"]["share"]
chg = RI["Change: colour"]["share"] + RI["Change: HOG"]["share"]
P("Grad-CAM [14] highlights the image regions that support a prediction. {f:gradcam} applies it to eight randomly drawn buildings. In the correctly classified undamaged and destroyed examples, the networks mostly respond to the building itself. In the "
  "misclassified minor and major examples, the response often lies on the surroundings. Eight buildings are only an illustration, not a statistical result.")
fig(FIG / "rep_gradcam.png", "gradcam", "Grad-CAM maps on the post-disaster image. || Two random official-test buildings per damage level, seed 42; bright = strong support for the predicted class. The text under each map is the prediction; ✓ = correct, ✗ = wrong.",
    "Pre and post crops with Grad-CAM heat maps of CNN-A and CNN-B.", 13.6)
P(f"The Random Forest offers a similar view. Features of the post-disaster image account for {pct(post)} of its total impurity-based importance, change features for {pct(chg)} and pre-disaster colours for {pct(RI['Pre image: colour']['share'])}. "
  f"The post-disaster image is the largest single source of information here too, although this kind of importance is only a rough guide when features are correlated.")

# ------------------------------------------------------------------ 6 discussion
H("Discussion")
H("Were the expectations met?", 2)
d_min = S["cnn_b"]["f1"]["mean"][1] - S["cnn_a"]["f1"]["mean"][1]
B("**CNNs outperform the Random Forest: confirmed.** The gap is large, stable over seeds and visible in every damage level.")
B("**The pre-disaster image helps, especially for minor and major damage: not confirmed.** "
  f"On the official test the F1 difference is {d_min if abs(d_min) >= .001 else "below 0.001"} for minor and {sg(S['cnn_b']['f1']['mean'][2] - S['cnn_a']['f1']['mean'][2])} for major damage.")
B("**Most errors lie between neighbouring levels: confirmed**, but the main confusion is minor versus no damage, not minor versus major as the proposal assumed.")
H("Why does the second image add so little?", 2)
P("Three explanations are plausible, but none was tested separately. First, much of the visible damage, such as debris, burnt ground, covered roofs or flood water, can be recognised without a reference image. Second, the wide crop already contains "
  "a kind of reference, because neighbouring buildings are visible. Third, the two images differ in light, season and viewing angle, so many changes between them have nothing to do with damage. The mixed results of Xu et al. [2] point in the same direction: the second image helped only in a two-branch design, by 0.01 to 0.03 AUC. CNN-B compares the images only after global pooling, when "
  "their spatial layout is lost. A network that compares feature maps position by position, as in [5] and [7], might use the second image better.")
H("Practical meaning", 2)
P("CNN-A is the more useful model in practice. It is as accurate for all practical purposes, trains faster and works when no pre-disaster image is available. Its output could rank areas for inspection, but it should not decide about single buildings: more than one in ten "
  "damaged buildings is missed.")

# ------------------------------------------------------------------ 7 limitations
H("Limitations")
B("**Same disasters in training and test.** The official test contains new tiles, but from the same 10 disasters. Performance on an unseen disaster was not measured and may be lower.")
B("**No usable earthquake performance.** xBD has very few damaged earthquake buildings and does not include the 2023 Türkiye earthquakes. That connection is motivation only.")
B("**Known building outlines.** A real system would first have to find the buildings, and errors in that step would add to the errors reported here.")
B("**View from above and subjective labels.** Damage to walls and interiors is invisible, and the border between minor and major damage is a matter of judgement.")
B("**Internal test seen earlier.** The internal test had been evaluated for the progress report. No setting was selected with it, but the official test is the cleaner estimate.")
B("**Limited search.** Each setting was compared with a single seed, so small differences in {t:tuning} may be chance. Only one backbone and one way of combining the two images were tested.")

# ------------------------------------------------------------------ 8 conclusion
H("Conclusion")
P(f"This project compared two CNN configurations and a Random Forest for grading building damage in satellite images. On {O['n']:,} buildings from the official xBD test set, both CNNs reach a macro-F1 of about 0.78, clearly above the tuned Random Forest "
  f"({mf1('rf'):.2f}). The central hypothesis was not supported: the pre-disaster image improves the result by less than 0.01, and not consistently. On validation, showing more of the surroundings and weighting the classes more gently together brought more than the second image.")
P("The two most useful next steps are to train with real earthquake damage and to hold out whole disasters for testing, which would show how the models behave in a new event. A third step would be a Siamese network that compares the two images before pooling.")

# ------------------------------------------------------------------ references
H("References", num=False)
for r in ["R. Gupta et al., “xBD: A dataset for assessing building damage from satellite imagery,” 2019, arXiv:1911.09296.",
          "J. Z. Xu, W. Lu, Z. Li, P. Khaitan, and V. Zaytseva, “Building damage detection in satellite imagery using convolutional neural networks,” 2019, arXiv:1910.06444.",
          "E. Weber and H. Kané, “Building disaster damage assessment in satellite imagery with multi-temporal fusion,” 2020, arXiv:2004.05525.",
          "R. Gupta and M. Shah, “RescueNet: Joint building segmentation and damage assessment from satellite imagery,” 2020, arXiv:2004.07312.",
          "Y. Shen et al., “BDANet: Multiscale convolutional neural network with cross-directional attention for building damage assessment from satellite images,” ~IEEE Trans. Geosci. Remote Sens.~, vol. 60, pp. 1–14, 2022, doi: 10.1109/TGRS.2021.3080580.",
          "I. Bouchard, M.-È. Rancourt, D. Aloise, and F. Kalaitzis, “On transfer learning for building damage assessment from satellite imagery in emergency contexts,” ~Remote Sens.~, vol. 14, no. 11, art. 2532, 2022, doi: 10.3390/rs14112532.",
          "R. Caye Daudt, B. Le Saux, and A. Boulch, “Fully convolutional Siamese networks for change detection,” in ~Proc. IEEE Int. Conf. Image Process. (ICIP)~, 2018, pp. 4063–4067, doi: 10.1109/ICIP.2018.8451652.",
          "K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in ~Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)~, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.",
          "O. Russakovsky et al., “ImageNet large scale visual recognition challenge,” ~Int. J. Comput. Vis.~, vol. 115, no. 3, pp. 211–252, 2015, doi: 10.1007/s11263-015-0816-y.",
          "I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” 2017, arXiv:1711.05101.",
          "I. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” 2016, arXiv:1608.03983.",
          "L. Breiman, “Random forests,” ~Mach. Learn.~, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.",
          "N. Dalal and B. Triggs, “Histograms of oriented gradients for human detection,” in ~Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR)~, 2005, vol. 1, pp. 886–893, doi: 10.1109/CVPR.2005.177.",
          "R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in ~Proc. IEEE Int. Conf. Comput. Vis. (ICCV)~, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74."]:
    REFN = globals().get("REFN", 0) + 1
    p = runs(doc.add_paragraph(), f"[{REFN}]\t{r}", 11)
    q = p.paragraph_format
    q.left_indent, q.first_line_indent, q.space_after, q.line_spacing = Cm(1), Cm(-1), Pt(5), 1.0
    q.tab_stops.add_tab_stop(Cm(1))

# ------------------------------------------------------------------ appendices
H("Appendix A. Results per Disaster", num=False)
rows = [["Disaster", "Buildings", "Damaged", "RF", "CNN-A", "CNN-B", "RF", "CNN-A", "CNN-B"]]
for d in sorted(S["rf"]["per_disaster"]):
    v = {t: S[t]["per_disaster"][d] for t in T}
    rows.append([d.replace("-", " ").title().replace("Socal", "SoCal"), f"{v['rf']['n']:,}", f"{v['rf']['n_damaged']:,}"] + [f"{v[t]['macro_f1']:.3f}" for t in T] + [pct(v[t]["damaged_recall"]) for t in T])
cap_w = [3.5, 1.8, 1.9, 1.3, 1.6, 1.6, 1.3, 1.6, 1.6]
rows[0] = ["Disaster", "Buildings", "Damaged", "F1 RF", "F1 CNN\u2011A", "F1 CNN\u2011B", "Rec. RF", "Rec. CNN\u2011A", "Rec. CNN\u2011B"]
table(rows, cap_w, "perdis", "Macro-F1 (F1) and share of damaged buildings recognised as damaged (Rec.) per disaster on the official test, mean over three seeds.", size=9.5,
      note="Macro-F1 covers the damage levels present in the disaster. A building counts as recognised if any damage level is predicted.")

H("Appendix B. Changes Compared with the Proposal", num=False)
table([["Topic", "Proposal", "Final project and reason"],
       ["Context margin", "Small margin", "75% of the building size on each side; better on validation"],
       ["CNN class weights", "Class-weighted loss, form not specified", "Square root of balanced weights; better on validation"],
       ["Random Forest", "Change features only", "Post- and pre-disaster features added to the change features; leaf size and features per split tuned"],
       ["Test data", "15% internal test, used once", "Internal test also reported in the progress report; official xView2 test added and used once"],
       ["Prediction", "Not specified", "CNN predictions averaged over 8 flips and rotations"],
       ["Repetitions", "Fixed random seeds", "Three seeds per model, with confidence intervals"]],
      [3.2, 4.8, 8.0], "changes", "Differences between the proposal and the final project.", left=(0, 1, 2))

H("Appendix C. Reproducibility", num=False)
P("The code is in the folder ~src~. The file ~README.md~ lists every command in order, from cropping the images to building this report, and ~requirements.txt~ lists the package versions. The selected settings are stored in "
  "~results/final/config.json~, and the evaluation script refuses to run on the official test a second time. All numbers and tables of results in this report are read directly from the saved result files.")
P("The split uses seed 42 and the models use seeds 42, 43 and 44. Repeated runs can still differ slightly, because some GPU operations are not deterministic. The experiments ran on a laptop with an NVIDIA RTX 4060 GPU (8 GB), using Python 3.12, PyTorch 2.5.1 and scikit-learn 1.7.2.")

assert len(used) == sum(map(len, ORDER.values())), "a display is missing"
doc.core_properties.title, doc.core_properties.author = TITLE, "Muhammet Selman Şimşek"
out = ROOT / f"Muhammet_Selman_Simsek_{STUDENT_NO}_Final_Report.docx"
doc.save(out)
print("saved", out.name, "| tables/figures:", len(used))
