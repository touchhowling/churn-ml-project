"""Build executive slides (Churn_ML_Executive_Slides.pptx) from metrics + figures."""
import json

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

M = json.load(open("figures/metrics.json"))
R, B, BEST, BM = M["results"], M["business"], M["best_model"], M["best_metrics"]

BLUE = RGBColor(0x1E, 0x40, 0xAF)
DARK = RGBColor(0x1F, 0x29, 0x37)
GREY = RGBColor(0x55, 0x55, 0x55)
GREEN = RGBColor(0x16, 0xA3, 0x4A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def slide():
    return prs.slides.add_slide(BLANK)


def box(s, l, t, w, h):
    tb = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tb.text_frame.word_wrap = True
    return tb.text_frame


def setpara(p, text, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT, bullet=False):
    p.text = text
    p.alignment = align
    for r in p.runs:
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
        r.font.name = "Calibri"


def band(s, color=BLUE, h=1.1):
    from pptx.enum.shapes import MSO_SHAPE
    shp = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def title_bar(s, text, sub=None):
    band(s, BLUE, 1.15)
    tf = box(s, 0.5, 0.18, 12.3, 0.9)
    setpara(tf.paragraphs[0], text, size=30, bold=True, color=WHITE)
    if sub:
        p = tf.add_paragraph()
        setpara(p, sub, size=14, color=RGBColor(0xDB, 0xEA, 0xFE))


def bullets(tf, items, size=18, gap=6):
    first = True
    for it in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        txt, b, col = (it, False, DARK) if isinstance(it, str) else it
        setpara(p, "•  " + txt, size=size, bold=b, color=col)
        p.space_after = Pt(gap)


# ---------- Slide 1: Title ----------
s = slide()
from pptx.enum.shapes import MSO_SHAPE
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
bg.fill.solid(); bg.fill.fore_color.rgb = BLUE; bg.line.fill.background(); bg.shadow.inherit = False
tf = box(s, 1.0, 2.3, 11.3, 2.5)
setpara(tf.paragraphs[0], "Predicting Customer Churn with Machine Learning",
        size=40, bold=True, color=WHITE)
p = tf.add_paragraph()
setpara(p, "Turning customer data into retained revenue", size=20,
        color=RGBColor(0xDB, 0xEA, 0xFE))
p = tf.add_paragraph()
setpara(p, "ML Engineering Team  ·  Executive Decision Review  ·  22 June 2026",
        size=14, color=RGBColor(0xBF, 0xDB, 0xFE))

# ---------- Slide 2: Business problem ----------
s = slide()
title_bar(s, "The Business Problem", "Why churn is an executive priority")
tf = box(s, 0.6, 1.5, 7.2, 5.4)
bullets(tf, [
    (f"~{M['churn_rate']:.0%} of customers churn each cycle", True, RGBColor(0xDC,0x26,0x26)),
    "Acquiring a new customer costs 5–7x more than keeping one",
    "Rule-based flags miss subtle, multi-factor churn patterns",
    "We need to identify at-risk customers BEFORE they leave",
    "",
    ("The ask: a model that ranks every customer by churn risk", True, BLUE),
    "…so the retention team targets the right people with the right offer.",
], size=19, gap=10)
s.shapes.add_picture("figures/01_churn_distribution.png", Inches(8.0), Inches(1.7),
                     width=Inches(4.7))

# ---------- Slide 3: Data & approach ----------
s = slide()
title_bar(s, "Data & Approach", "CRISP-DM, end to end")
tf = box(s, 0.6, 1.4, 6.1, 5.6)
bullets(tf, [
    (f"{M['n_rows']:,} customers · 19 features", True, BLUE),
    "Demographics, contract, services, billing",
    "Data was NOT clean — we fixed it:",
    "   – blank charges for new customers",
    "   – duplicate rows · missing values",
    "Standardize + one-hot encode in a leak-proof pipeline",
    "Trained 5 algorithms; 20% held-out test set",
], size=18, gap=8)
s.shapes.add_picture("figures/02_churn_by_contract.png", Inches(7.0), Inches(1.5),
                     width=Inches(5.9))
tf2 = box(s, 7.0, 6.4, 5.9, 0.7)
setpara(tf2.paragraphs[0],
        "Month-to-month + low tenure = highest risk → clearest retention levers",
        size=13, color=GREY, align=PP_ALIGN.CENTER)

# ---------- Slide 4: Model comparison ----------
s = slide()
title_bar(s, "Model Evaluation", "Selected on ROC-AUC and recall (catching churners)")
s.shapes.add_picture("figures/06_model_comparison.png", Inches(0.5), Inches(1.4),
                     width=Inches(6.6))
s.shapes.add_picture("figures/05_roc_comparison.png", Inches(7.3), Inches(1.4),
                     width=Inches(5.5))
tf = box(s, 0.6, 6.55, 12.2, 0.8)
setpara(tf.paragraphs[0],
        f"Winner: {BEST} — ROC-AUC {BM['roc_auc']:.2f}, recall {BM['recall']:.0%} on "
        f"churners. Interpretable, fast to score, easy to monitor.",
        size=16, bold=True, color=BLUE, align=PP_ALIGN.CENTER)

# ---------- Slide 5: Business impact ----------
s = slide()
title_bar(s, "Business Impact", "What the model is worth")
# KPI cards
cards = [
    (f"{BM['recall']:.0%}", "of churners caught", BLUE),
    (f"${B['revenue_saved']/1000:,.0f}K", "revenue saved (test set)", GREEN),
    (f"${B['net_benefit']/1000:,.0f}K", "net benefit", GREEN),
    (f"{B['roi']:.1f}x", "campaign ROI", RGBColor(0xEA,0x58,0x0C)),
]
x = 0.6
for val, lab, col in cards:
    c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.6),
                           Inches(2.9), Inches(2.0))
    c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xF1,0xF5,0xF9)
    c.line.color.rgb = col; c.line.width = Pt(2); c.shadow.inherit = False
    ct = c.text_frame; ct.word_wrap = True
    setpara(ct.paragraphs[0], val, size=40, bold=True, color=col, align=PP_ALIGN.CENTER)
    p = ct.add_paragraph(); setpara(p, lab, size=15, color=DARK, align=PP_ALIGN.CENTER)
    x += 3.1
tf = box(s, 0.6, 3.9, 12.2, 3.0)
bullets(tf, [
    (f"Target {B['customers_targeted']:,} predicted churners, save ~"
     f"{B['estimated_customers_saved']:.0f} of them", True, DARK),
    f"Conservative assumptions: ${B['avg_monthly_charge']:.0f}/mo, "
    f"{B['assumed_clv_months']}-mo lifetime (CLV ≈ ${B['estimated_clv']:,.0f}), "
    f"{B['assumed_save_rate']:.0%} save rate",
    "Scales to ~5x this impact across the full base each quarter",
    ("Net positive ROI even before accounting for brand & referral value", True, GREEN),
], size=17, gap=8)

# ---------- Slide 6: Deployment ----------
s = slide()
title_bar(s, "Deployment & Assurance", "How we ship it and keep it working")
tf = box(s, 0.6, 1.5, 6.0, 5.4)
items = [
    "Package full pipeline (joblib) — no train/serve skew",
    "Serve via FastAPI + Docker on autoscaling cloud",
    "Nightly batch scores base → ranked CRM risk list",
    "Monitor drift (PSI), latency, live precision/recall",
    "Monthly CI/CD retrain w/ no-regression gate + A/B",
    "Governance: MLflow registry, model card, fairness checks",
]
first = True
for it in items:
    p = tf.paragraphs[0] if first else tf.add_paragraph(); first = False
    setpara(p, "•  " + it, size=18, color=DARK); p.space_after = Pt(10)
s.shapes.add_picture("figures/07_confusion_matrix.png", Inches(7.0), Inches(1.5),
                     width=Inches(4.0))
tf2 = box(s, 6.8, 5.0, 6.2, 2.2)
bullets(tf2, [
    ("Alert if AUC < 0.72", True, RGBColor(0xDC,0x26,0x26)),
    "Human-in-the-loop review of offer list",
    "Phased rollout: start with highest-risk decile",
], size=16, gap=8)

# ---------- Slide 7: Recommendation ----------
s = slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
bg.fill.solid(); bg.fill.fore_color.rgb = BLUE; bg.line.fill.background(); bg.shadow.inherit = False
tf = box(s, 1.0, 1.6, 11.3, 4.5)
setpara(tf.paragraphs[0], "Recommendation", size=36, bold=True, color=WHITE)
for txt in [
    f"Approve the {BEST} model for a phased production launch.",
    f"ROC-AUC {BM['roc_auc']:.2f} · recall {BM['recall']:.0%} · "
    f"ROI ≈ {B['roi']:.1f}x under conservative assumptions.",
    "Begin with a controlled A/B retention campaign on the highest-risk decile,",
    "then scale across the base with continuous monitoring and monthly retraining.",
]:
    p = tf.add_paragraph(); setpara(p, txt, size=21, color=WHITE); p.space_after = Pt(14)
p = tf.add_paragraph()
setpara(p, "Interpretable · Profitable · Production-ready", size=20, bold=True,
        color=RGBColor(0xBB,0xF7,0xD0))

prs.save("Churn_ML_Executive_Slides.pptx")
print("Wrote Churn_ML_Executive_Slides.pptx with", len(prs.slides._sldIdLst), "slides")
