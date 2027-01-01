"""Build the poster (PowerPoint, 50.8 x 28.575 cm). Every result is read from results/ and data/.

Usage: python src/build_poster.py
"""
import io
import json

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

from common import RESULTS, ROOT, STUDENT_NO

# ------------------------------------------------------------------ numbers
F = RESULTS / "final"
J = lambda p: json.loads(p.read_text())
O, IT, CFG, EX = J(F / "eval_official_test.json"), J(F / "eval_test.json"), J(F / "config.json"), J(F / "report_extras.json")
S, MAJ = O["summary"], O["majority"]
D = ROOT / "data" / CFG["crops"]
meta = {s: pd.read_csv(D / f"{s}.csv") for s in ("train", "val", "test", "official_test")}
n = {s: len(m) for s, m in meta.items()}
share = meta["train"].label.value_counts(normalize=True).sort_index()
f1 = {t: S[t]["macro_f1"]["mean"] for t in S}
gain, gain_it = O["b_minus_a"], IT["b_minus_a"]["mean"]
mex = meta["official_test"].query("disaster == 'mexico-earthquake'")
mex_dam = int((mex.label > 0).sum())
mex_train = int((meta["train"].query("disaster == 'mexico-earthquake'").label > 0).sum())
sg = lambda x: f"{x:+.3f}".replace("-", "−")
miss = 1 - EX["cnn_b"]["binary_recall"]
assert f1["cnn_b"] - f1["cnn_a"] < 0.01 and gain_it < 0

# ------------------------------------------------------------------ look
C = lambda h: RGBColor.from_string(h)
INK, TXT, MUTE, TINT, LINE, RUST, PALE = "1F2D2B", "26302E", "5C6B67", "EFF3F1", "C9D3CF", "B8461B", "FBE9DF"
DAMAGE = ["5E8C74", "E3A72F", "D96B27", "8E2318"]                      # none -> destroyed
prs = Presentation()
prs.slide_width, prs.slide_height = Cm(50.8), Cm(28.575)
sl = prs.slides.add_slide(prs.slide_layouts[5])                        # title only
sh = sl.shapes


def box(x, y, w, h, fill, kind=MSO_SHAPE.RECTANGLE, name="Panel", radius=None, line=None):
    s = sh.add_shape(kind, Cm(x), Cm(y), Cm(w), Cm(h))
    s.name, s.shadow.inherit = name, False
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = C(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb, s.line.width = C(line), Pt(1.25)
    else:
        s.line.fill.background()
    if radius is not None:
        s.adjustments[0] = radius
    return s


def write(tf, paras, size, color=TXT, align=None, after=0, bold=False):
    """paras: list of paragraphs; a paragraph is a string or a list of (text, options)."""
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, p in enumerate(paras):
        q = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        q.space_after = Pt(after)
        if align:
            q.alignment = align
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = q.add_run()
            r.text = t
            r.font.name, r.font.size, r.font.bold = "Arial", Pt(o.get("size", size)), o.get("bold", bold)
            r.font.color.rgb = C(o.get("color", color))
            r.font.italic = o.get("italic")


def text(x, y, w, h, paras, size=16, anchor=MSO_ANCHOR.TOP, name="Text", **k):
    s = sh.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    s.name = name
    s.text_frame.vertical_anchor = anchor
    write(s.text_frame, [paras] if isinstance(paras, str) else paras, size, **k)
    return s


def heading(x, y, w, num, title):
    b = box(x, y, 1.0, 1.0, RUST, MSO_SHAPE.OVAL, f"Badge {num}")
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    write(b.text_frame, [str(num)], 16, "FFFFFF", PP_ALIGN.CENTER, bold=True)
    text(x + 1.3, y, w - 1.3, 1.0, title, 21, MSO_ANCHOR.MIDDLE, f"Heading {num}", color=INK, bold=True)


def node(x, y, w, h, label, fill=TINT, color=INK, size=14):
    s = box(x, y, w, h, fill, MSO_SHAPE.ROUNDED_RECTANGLE, "Node", 0.12)
    s.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    write(s.text_frame, label.split("\n"), size, color, PP_ALIGN.CENTER, bold=True)


def arrow(x1, y1, x2, y2):
    c = sh.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x1), Cm(y1), Cm(x2), Cm(y2))
    c.name, c.line.width, c.line.color.rgb = "Arrow", Pt(2), C(MUTE)
    c.line._get_or_add_ln().append(c._element.makeelement(qn("a:tailEnd"), {"type": "triangle"}))


X = np.load(D / "train.npy", mmap_mode="r")


def photo(i, q, x, y, w, alt):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(X[i, q])).resize((512, 512), Image.LANCZOS).save(buf, "PNG")
    buf.seek(0)
    p = sh.add_picture(buf, Cm(x), Cm(y), Cm(w), Cm(w))
    p.name = alt
    p._element.nvPicPr.cNvPr.set("descr", alt)


# ------------------------------------------------------------------ header
box(0, 0, 50.8, 3.55, INK, name="Header")
box(1.1, 0.22, 3.1, 3.1, "FFFFFF", MSO_SHAPE.OVAL, "Logo disc")
logo = sh.add_picture(str(RESULTS / "report_assets" / "ankara_logo_template.png"), Cm(1.32), Cm(0.48), Cm(2.66))
logo.auto_shape_type = MSO_SHAPE.OVAL
logo.name = "Ankara University logo"
logo._element.nvPicPr.cNvPr.set("descr", "Ankara University logo")
text(4.9, 0.3, 44.8, 0.7, "ANKARA UNIVERSITY  /  FACULTY OF ENGINEERING  /  DEPARTMENT OF COMPUTER ENGINEERING", 15, color="DDE6E2", bold=True)
t = sh.title
sh._spTree.append(t._element)                                        # bring the title in front of the header
t.left, t.top, t.width, t.height = Cm(4.9), Cm(0.98), Cm(44.8), Cm(1.5)
t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
write(t.text_frame, ["Post-Disaster Building Damage Classification from Satellite Images"], 34, "FFFFFF", PP_ALIGN.LEFT, bold=True)
text(4.9, 2.55, 44.8, 0.7, f"Muhammet Selman Şimşek, {STUDENT_NO}   |   COM4573 Artificial Neural Networks   |   Fall 2026-2027", 16, color="FFFFFF")

# ------------------------------------------------------------------ row 1
Y = 4.1
box(1.1, Y, 15.4, 7.35, TINT, MSO_SHAPE.ROUNDED_RECTANGLE, "Abstract card", 0.03)
text(1.7, Y + 0.35, 14.2, 1.0, "Abstract", 21, MSO_ANCHOR.MIDDLE, "Heading Abstract", color=INK, bold=True)
text(1.7, Y + 1.5, 14.2, 4.4,
     "Rescue teams need to know quickly which buildings are damaged. Two convolutional neural networks (CNNs) and a "
     "Random Forest grade single buildings into four damage levels. "
     f"Both CNNs reach a macro-F1 of 0.78, against {f1['rf']:.2f} for the Random Forest. "
     "Adding the pre-disaster image changes almost nothing.", 16.5)
text(1.7, Y + 5.9, 14.2, 1.3, "Keywords: damage assessment, satellite imagery, CNN, Siamese network, Random Forest", 14.5, color=RUST, bold=True)

heading(17.5, Y + 0.1, 12.4, 1, "Introduction & Objective")
text(17.5, Y + 1.5, 12.2, 2.6, "Ground surveys are slow and dangerous. Satellites cover the whole area within days, but someone has to grade every building.", 16.5)
box(17.5, Y + 4.55, 12.2, 2.8, PALE, MSO_SHAPE.ROUNDED_RECTANGLE, "Question card", 0.06)
text(18.0, Y + 4.55, 11.2, 2.8, [[("Research question  ", dict(color=RUST, bold=True)),
     ("Does a network grade damage better when it also sees the building before the disaster [2]?", {})]], 16.5, MSO_ANCHOR.MIDDLE)

heading(30.9, Y + 0.1, 18.8, 2, "Dataset & Preprocessing")
text(30.9, Y + 1.5, 7.0, 6.0, [
    f"xBD [1]: {sum(n.values()):,} buildings from 10 disasters.",
    "Same square crop before and after, 128 × 128 px, with 75% margin.",
    "ImageNet scaling. Flips and 90° turns in training only."], 15.5, after=5)
EXAMPLES = [(2777, "No damage"), (40730, "Minor"), (12848, "Major"), (95004, "Destroyed")]    # hand-picked clear training examples
g, w = 0.46, 2.3
for c, (i, lab) in enumerate(EXAMPLES):
    assert meta["train"].label[i] == c
    x = 39.1 + c * (w + g)
    text(x - 0.25, Y + 1.35, w + 0.5, 0.6, lab, 13.5, color=INK, bold=True, align=PP_ALIGN.CENTER)
    for q, when in enumerate(("before", "after")):
        photo(i, q, x, Y + 2.0 + q * (w + 0.1), w, f"{lab} example {when} the disaster")
    s = box(x, Y + 6.75, w, 0.6, DAMAGE[c], name="Class share")
    s.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    write(s.text_frame, [f"{100 * share[c]:.0f}%"], 13.5, INK if c == 1 else "FFFFFF", PP_ALIGN.CENTER, bold=True)
for q, lab in enumerate(("before", "after")):
    s = text(37.55, Y + 2.0 + q * (w + 0.1) + w / 2 - 0.3, 1.45, 0.6, lab, 11.5, color=MUTE, align=PP_ALIGN.RIGHT)

text(35.4, Y + 6.8, 3.6, 0.6, "training share", 11.5, color=MUTE, align=PP_ALIGN.RIGHT)

# ------------------------------------------------------------------ row 2, left: methods
Y, x0 = 12.0, 1.1
heading(x0, Y, 19.4, 3, "Methodology & ANN Architectures")
ex = 103865
text(x0, Y + 1.2, 19.4, 0.7, [[("CNN-A", dict(bold=True, color=RUST)), ("  sees only the image after the disaster", {})]], 15)
ya = Y + 2.0
photo(ex, 1, x0, ya, 1.7, "Crop after the disaster")
arrow(2.9, ya + .85, 3.6, ya + .85)
node(3.7, ya, 4.2, 1.7, "ResNet-18 [3]\npretrained")
arrow(8.0, ya + .85, 8.7, ya + .85)
node(8.8, ya, 4.0, 1.7, "512 features")
arrow(12.9, ya + .85, 13.6, ya + .85)
node(13.7, ya, 3.2, 1.7, "Dense 256\ndropout 0.3")
arrow(17.0, ya + .85, 17.6, ya + .85)
node(17.7, ya, 2.8, 1.7, "4-way\nsoftmax", INK, "FFFFFF")

text(x0, Y + 4.0, 19.4, 0.7, [[("CNN-B (Siamese [4])", dict(bold=True, color=RUST)), ("  compares before and after with shared weights", {})]], 15)
yb = Y + 4.8
photo(ex, 0, x0, yb, 1.7, "Crop before the disaster")
photo(ex, 1, x0, yb + 1.9, 1.7, "Crop after the disaster")
arrow(2.9, yb + .85, 3.6, yb + .85)
arrow(2.9, yb + 2.75, 3.6, yb + 2.75)
node(3.7, yb, 4.2, 3.6, "ResNet-18\none network,\nused twice")
arrow(8.0, yb + 1.8, 8.7, yb + 1.8)
node(8.8, yb + .5, 4.0, 2.6, "before, after,\n|difference|\n1536 features", PALE)
arrow(12.9, yb + 1.8, 13.6, yb + 1.8)
node(13.7, yb + .95, 3.2, 1.7, "Dense 256\ndropout 0.3")
arrow(17.0, yb + 1.8, 17.6, yb + 1.8)
node(17.7, yb + .95, 2.8, 1.7, "4-way\nsoftmax", INK, "FFFFFF")
text(x0, Y + 8.65, 19.4, 0.7, [[("Baseline", dict(bold=True, color=RUST)), ("  Random Forest [5]: 300 trees, 810 colour and edge features", {})]], 15)
# ------------------------------------------------------------------ experimental setup strip
ys = 21.6
heading(x0, ys, 19.4, 4, "Experimental Setup")
SEG = [("70% train", 9.4, INK), ("15% val.", 2.3, "4F6F68"), ("15% test", 2.3, "7A5A3A")]
xx = x0
for lab, ww, col in SEG + [("Official test, used once", 4.95, RUST)]:
    if lab.startswith("Off"):
        xx += 0.45
    s = box(xx, ys + 1.15, ww, 0.8, col, name="Split")
    s.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    write(s.text_frame, [lab], 12.5, "FFFFFF", PP_ALIGN.CENTER, bold=True)
    xx += ww

# ------------------------------------------------------------------ row 2, right: results
xr = 21.7
heading(xr, Y, 28.0, 5, "Results & Evaluation")
text(xr, Y + 1.25, 28.0, 0.8, f"Both CNNs clearly beat the Random Forest on {n['official_test']:,} unseen buildings", 18, color=RUST, bold=True)
text(xr, Y + 2.2, 13.6, 0.7, "Official test (%), mean of three seeds", 14.5, color=INK, bold=True)
cd = CategoryChartData()
cd.categories = ["Always “no damage”", "Random Forest", "CNN-A", "CNN-B"]
cd.add_series("Accuracy", [round(100 * v, 1) for v in [MAJ["accuracy"]] + [S[t]["accuracy"]["mean"] for t in ("rf", "cnn_a", "cnn_b")]])
cd.add_series("Macro-F1", [round(100 * v, 1) for v in [MAJ["macro_f1"]] + [f1[t] for t in ("rf", "cnn_a", "cnn_b")]])
gf = sh.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Cm(xr - 0.2), Cm(Y + 2.8), Cm(14.0), Cm(5.7), cd)
gf.name = "Accuracy and macro-F1 chart"
ch = gf.chart
ch.font.size, ch.font.name, ch.font.color.rgb = Pt(13), "Arial", C(TXT)
ch.has_legend, ch.has_title = True, False
ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
va = ch.value_axis
va.minimum_scale, va.maximum_scale, va.visible, va.has_major_gridlines = 0, 100, False, False
ch.category_axis.format.line.color.rgb = C(LINE)
pl = ch.plots[0]
pl.gap_width, pl.overlap, pl.has_data_labels = 55, -4, True
pl.data_labels.position, pl.data_labels.number_format, pl.data_labels.number_format_is_linked = XL_LABEL_POSITION.OUTSIDE_END, "0.0", False
pl.data_labels.font.size = Pt(13)
for ser, col in zip(pl.series, ("A9B8B3", RUST)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = C(col)

xh = 36.3
text(xh, Y + 2.2, 13.4, 0.7, "F1 per damage level: minor damage is hardest", 14.5, color=INK, bold=True)
RAMP = lambda v: "".join(f"{round(a + (b - a) * v):02X}" for a, b in zip((0xFB, 0xE9, 0xDF), (0x9A, 0x36, 0x10)))
tb = sh.add_table(4, 5, Cm(xh), Cm(Y + 3.05), Cm(13.4), Cm(3.2))
tb.name = "F1 per damage level"
tb._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"    # no style
tb = tb.table
for j, ww in enumerate((3.4, 2.5, 2.5, 2.5, 2.5)):
    tb.columns[j].width = Cm(ww)
rows = [["", "No dam.", "Minor", "Major", "Destr."]] + [[lab] + S[k]["f1"]["mean"] for lab, k in
        (("Rand. Forest", "rf"), ("CNN-A", "cnn_a"), ("CNN-B", "cnn_b"))]
for r, row in enumerate(rows):
    tb.rows[r].height = Cm(0.8)
    for c, v in enumerate(row):
        cell = tb.cell(r, c)
        num = not isinstance(v, str)
        k = (v - 0.45) / 0.5 if num else 0
        write(cell.text_frame, [f"{v:.2f}" if num else v], 14, "FFFFFF" if k > 0.6 else TXT, PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER, bold=True)
        cell.margin_left = cell.margin_right = Cm(0.05)
        cell.margin_top = cell.margin_bottom = Cm(0.05)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        if num:
            cell.fill.solid()
            cell.fill.fore_color.rgb = C(RAMP(min(max(k, 0), 1)))
box(xh, Y + 6.6, 13.4, 1.9, PALE, MSO_SHAPE.ROUNDED_RECTANGLE, "Gain card", 0.08)
text(xh + 0.4, Y + 6.6, 4.4, 1.9, sg(gain["mean"]), 32, MSO_ANCHOR.MIDDLE, color=RUST, bold=True)
text(xh + 4.9, Y + 6.6, 8.2, 1.9, f"macro-F1 from adding the before image ({sg(gain_it)} on the 15% test)", 14.5, MSO_ANCHOR.MIDDLE)

# ------------------------------------------------------------------ row 3, right
yd = 20.9
heading(xr, yd, 13.6, 6, "Discussion & Limitations")
rec = {t: S[t]["per_disaster"]["mexico-earthquake"] for t in ("cnn_a", "cnn_b")}
text(xr, yd + 1.25, 13.3, 2.6,
     f"Most errors are one level off. CNN-B misses {100 * miss:.0f}% of damaged buildings, and the Mexico earthquake is not "
     f"detected: {100 * rec['cnn_b']['damaged_recall']:.0f}% of {mex_dam} damaged buildings. Training had only "
     f"{mex_train} such examples.", 14.5)
heading(xh, yd, 13.4, 7, "Conclusion & Future Work")
text(xh, yd + 1.25, 13.4, 2.6,
     "The image before the disaster brought almost no benefit. Next: add earthquake damage to training, "
     "test on whole unseen disasters, and compare the two images before pooling.", 14.5)

# setup details under the split bar
text(x0, ys + 2.1, 19.4, 0.9, "Split by image tile. AdamW, learning rate 0.0003, batch 64, 6 epochs, weighted loss.", 13)

# ------------------------------------------------------------------ footer
yf = 24.95
box(0, yf, 50.8, 28.575 - yf, INK, name="Footer")
text(1.1, yf + 0.1, 30, 0.8, "IEEE References", 17, MSO_ANCHOR.MIDDLE, color="FFFFFF", bold=True)
IT_ = lambda a, b, c: [(a, {}), (b, dict(italic=True)), (c, {})]
text(1.1, yf + 0.85, 34.2, 2.5, [
    IT_("[1] R. Gupta et al., “xBD: A dataset for assessing building damage from satellite imagery,” 2019, arXiv:1911.09296.", "", ""),
    IT_("[2] J. Z. Xu et al., “Building damage detection in satellite imagery using convolutional neural networks,” 2019, arXiv:1910.06444.", "", ""),
    IT_("[3] K. He et al., “Deep residual learning for image recognition,” in ", "Proc. CVPR", ", 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90."),
    IT_("[4] R. Caye Daudt et al., “Fully convolutional Siamese networks for change detection,” in ", "Proc. ICIP", ", 2018, pp. 4063–4067, doi: 10.1109/ICIP.2018.8451652."),
    IT_("[5] L. Breiman, “Random forests,” ", "Mach. Learn.", ", vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.")], 11.5, color="FFFFFF")
text(xh, yf + 0.1, 13.4, 0.8, "Code & Reproducibility", 17, MSO_ANCHOR.MIDDLE, color="FFFFFF", bold=True)
text(xh, yf + 0.85, 13.4, 2.5, ["Python, PyTorch, scikit-learn. Seeds: 42, 43, 44.",
     [("github.com/selman2910/xbd-building-damage-classification", dict(bold=True))],
     "README.md lists every command; settings and metrics are included."], 12.5, color="FFFFFF", after=3)

OUT = ROOT / f"Muhammet_Selman_Simsek_{STUDENT_NO}_Poster.pptx"
prs.core_properties.title = "Post-Disaster Building Damage Classification from Satellite Images"
prs.core_properties.author = "Muhammet Selman Şimşek"
prs.save(OUT)
print(OUT.name)
