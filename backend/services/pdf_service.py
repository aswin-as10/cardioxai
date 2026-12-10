"""Clinical PDF report generator built with ReportLab."""

import base64
from datetime import datetime
import io
from typing import Any, Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from services.ml_service import metadata


def _cp_label(v: float) -> str:
    return {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-anginal Pain", 3: "Asymptomatic"}.get(
        int(v), "Unknown"
    )


def _sex_label(v: float) -> str:
    return "Male" if int(v) == 1 else "Female"


def _restecg_label(v: float) -> str:
    return {0: "Normal", 1: "ST-T Wave Abnormality", 2: "LV Hypertrophy"}.get(int(v), "Unknown")


def _slope_label(v: float) -> str:
    return {1: "Upsloping", 2: "Flat", 3: "Downsloping"}.get(int(v), "Unknown")


def _thal_label(v: float) -> str:
    return {3: "Normal", 6: "Fixed Defect", 7: "Reversible Defect"}.get(int(v), f"Value {int(v)}")


def generate_pdf_report(
    input_dict: dict[str, float],
    prob: float,
    explanation: dict[str, Any],
    shap_chart_b64: str,
    patient_info: Optional[dict[str, Any]] = None,
) -> str:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.5 * cm,
    )

    palette = {
        "navy": colors.HexColor("#0f2d5e"),
        "blue": colors.HexColor("#1a56db"),
        "lblue": colors.HexColor("#dbeafe"),
        "lblue2": colors.HexColor("#eff6ff"),
        "teal": colors.HexColor("#0e7490"),
        "lteal": colors.HexColor("#cffafe"),
        "red": colors.HexColor("#dc2626"),
        "lred": colors.HexColor("#fee2e2"),
        "orange": colors.HexColor("#d97706"),
        "lorange": colors.HexColor("#fef3c7"),
        "green": colors.HexColor("#16a34a"),
        "lgreen": colors.HexColor("#dcfce7"),
        "gray": colors.HexColor("#374151"),
        "lgray": colors.HexColor("#f1f5f9"),
        "lgray2": colors.HexColor("#e2e8f0"),
        "mgray": colors.HexColor("#64748b"),
        "dgray": colors.HexColor("#475569"),
        "white": colors.white,
    }

    def style(name: str, **kw: Any) -> ParagraphStyle:
        base = dict(fontName="Helvetica", fontSize=9, textColor=palette["gray"], leading=13)
        base.update(kw)
        return ParagraphStyle(name, **base)

    def para(txt: str, st: ParagraphStyle) -> Paragraph:
        return Paragraph(txt, st)

    def hr() -> HRFlowable:
        return HRFlowable(width="100%", thickness=0.5, color=palette["lgray2"], spaceAfter=5, spaceBefore=2)

    now = datetime.now().strftime("%B %d, %Y  •  %I:%M %p")
    pi = patient_info or {}
    width = doc.width
    story = []

    hdr_inner = Table(
        [[
            para("CardioXAI", style("h1", fontSize=22, fontName="Helvetica-Bold", textColor=palette["white"], alignment=TA_LEFT)),
            para("Heart Disease Risk Assessment Report", style("h2", fontSize=11, textColor=colors.HexColor("#93c5fd"), alignment=TA_LEFT)),
        ]],
        colWidths=[5.5 * cm, width - 5.5 * cm],
    )
    hdr_inner.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2)]))
    hdr = Table([[hdr_inner]], colWidths=[width])
    hdr.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), palette["navy"]), ("ROWPADDING", (0, 0), (-1, -1), 14)]))
    story.append(hdr)

    meta = Table(
        [[
            para(f"<b>Patient:</b>  {pi.get('name', 'Anonymous Patient')}", style("m1", fontSize=8.5, textColor=palette["navy"])),
            para(f"<b>Age / Sex:</b>  {input_dict.get('age', '—')} yrs  ·  {_sex_label(input_dict.get('sex', 1))}", style("m2", fontSize=8.5, textColor=palette["navy"])),
            para(f"<b>Report Date:</b>  {now}", style("m3", fontSize=8.5, textColor=palette["navy"])),
            para("<b>Model:</b>  Logistic Regression + Linear SHAP", style("m4", fontSize=8.5, textColor=palette["navy"])),
        ]],
        colWidths=[width / 4] * 4,
    )
    meta.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), palette["lblue"]),
            ("ROWPADDING", (0, 0), (-1, -1), 8),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#93c5fd")),
        ])
    )
    story.append(meta)
    story.append(Spacer(1, 0.35 * cm))

    risk_pct = round(prob * 100, 1)
    if prob > 0.7:
        rlabel, rcolor, rlcolor, rdesc = (
            "HIGH RISK",
            palette["red"],
            palette["lred"],
            "Significant cardiovascular risk detected. Comprehensive cardiac evaluation strongly recommended.",
        )
    elif prob > 0.4:
        rlabel, rcolor, rlcolor, rdesc = (
            "MODERATE RISK",
            palette["orange"],
            palette["lorange"],
            "Moderate cardiovascular risk. Some clinical parameters warrant further diagnostic screening.",
        )
    else:
        rlabel, rcolor, rlcolor, rdesc = (
            "LOW RISK",
            palette["green"],
            palette["lgreen"],
            "Low cardiovascular risk. Most indicators within safe physiological range.",
        )

    filled = int(risk_pct / 100 * 40)
    bar_filled = "█" * filled
    bar_empty = "░" * (40 - filled)

    verdict_left = Table(
        [
            [para(rlabel, style("rl", fontSize=20, fontName="Helvetica-Bold", textColor=palette["white"]))],
            [para(f"{risk_pct}% Probability", style("rp", fontSize=13, fontName="Helvetica-Bold", textColor=colors.HexColor("#fef9c3")))],
            [para(rdesc, style("rd", fontSize=8.5, textColor=colors.HexColor("#fef9c3"), leading=13))],
        ],
        colWidths=[8.5 * cm],
    )
    verdict_left.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), rcolor), ("ROWPADDING", (0, 0), (-1, -1), 7), ("LEFTPADDING", (0, 0), (-1, -1), 14)]))

    verdict_right = Table(
        [
            [para("<b>Risk Probability Gauge</b>", style("rg", fontSize=8, textColor=palette["dgray"]))],
            [para(f'<font color="#ef4444">{bar_filled}</font><font color="#d1d5db">{bar_empty}</font>', style("bar", fontSize=7, leading=10))],
            [para(f"0%{'':>18}50%{'':>18}100%", style("scale", fontSize=7, textColor=palette["mgray"]))],
            [para(f"<b>Model Accuracy:</b>  {metadata['lr_accuracy']*100:.1f}%    <b>AUC-ROC:</b>  {metadata['lr_auc']:.4f}", style("ma", fontSize=8, textColor=palette["dgray"]))],
        ],
        colWidths=[width - 8.5 * cm],
    )
    verdict_right.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), rlcolor), ("ROWPADDING", (0, 0), (-1, -1), 7), ("LEFTPADDING", (0, 0), (-1, -1), 14)]))

    verdict = Table([[verdict_left, verdict_right]], colWidths=[8.5 * cm, width - 8.5 * cm])
    verdict.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("INNERGRID", (0, 0), (-1, -1), 0, palette["white"])]))
    story.append(verdict)
    story.append(Spacer(1, 0.45 * cm))

    sec_s = style("sec", fontSize=11, fontName="Helvetica-Bold", textColor=palette["navy"], spaceBefore=6, spaceAfter=3)
    val_s = style("val", fontSize=8.5, textColor=palette["gray"])

    story.append(para("Clinical Input Parameters", sec_s))
    story.append(hr())

    params = [
        ("Age", f"{input_dict['age']} years", "Demographics"),
        ("Biological Sex", _sex_label(input_dict["sex"]), "Demographics"),
        ("Chest Pain Type", _cp_label(input_dict["cp"]), "Symptoms"),
        ("Resting Blood Pressure", f"{input_dict['trestbps']} mm Hg", "Vitals"),
        ("Serum Cholesterol", f"{input_dict['chol']} mg/dL", "Blood Labs"),
        ("Fasting Blood Sugar", "Yes (>120)" if input_dict["fbs"] == 1 else "No (≤120)", "Blood Labs"),
        ("Resting ECG", _restecg_label(input_dict["restecg"]), "ECG"),
        ("Max Heart Rate", f"{input_dict['thalach']} bpm", "Stress Test"),
        ("Exercise Angina", "Yes" if input_dict["exang"] == 1 else "No", "Stress Test"),
        ("ST Depression", f"{input_dict['oldpeak']} mm", "Stress Test"),
        ("ST Segment Slope", _slope_label(input_dict["slope"]), "Stress Test"),
        ("Major Vessels (ca)", str(int(input_dict["ca"])), "Angiography"),
        ("Thalassemia", _thal_label(input_dict["thal"]), "Perfusion MPI"),
    ]

    tag_colors = {
        "Demographics": ("#1d4ed8", "#eff6ff"),
        "Symptoms": ("#7c3aed", "#f5f3ff"),
        "Vitals": ("#0e7490", "#ecfeff"),
        "Blood Labs": ("#d97706", "#fffbeb"),
        "ECG": ("#be185d", "#fdf2f8"),
        "Stress Test": ("#dc2626", "#fff1f2"),
        "Angiography": ("#065f46", "#f0fdf4"),
        "Perfusion MPI": ("#6d28d9", "#faf5ff"),
    }

    def make_param_card(label: str, value: str, tag: str) -> Table:
        tc, bc = tag_colors.get(tag, ("#475569", "#f8fafc"))
        card = Table(
            [
                [para(f'<font color="{tc}"><b>{label}</b></font>', style(f"pl{label}", fontSize=8, fontName="Helvetica-Bold", textColor=colors.HexColor(tc)))],
                [para(f"<b>{value}</b>", style(f"pv{label}", fontSize=11, fontName="Helvetica-Bold", textColor=palette["navy"]))],
                [para(tag, style(f"pt{label}", fontSize=7, textColor=colors.HexColor(tc)))],
            ],
            colWidths=[(width - 0.6 * cm) / 3 - 0.3 * cm],
        )
        card.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bc)),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(tc + "44" if len(tc) == 7 else tc)),
                ("ROWPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (0, 0), 8),
                ("BOTTOMPADDING", (-1, -1), (-1, -1), 8),
            ])
        )
        return card

    col_w = (width - 0.4 * cm) / 3
    for row_start in range(0, 13, 3):
        row_cards = params[row_start : row_start + 3]
        while len(row_cards) < 3:
            row_cards.append(("", "", ""))
        cells = [make_param_card(lbl, val, tag) if lbl else para("", val_s) for lbl, val, tag in row_cards]
        row_t = Table([cells], colWidths=[col_w] * 3)
        row_t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        story.append(row_t)
        story.append(Spacer(1, 0.15 * cm))

    story.append(Spacer(1, 0.3 * cm))
    story.append(para("Explainable AI — Feature Impact Analysis (Linear SHAP)", sec_s))
    story.append(hr())
    story.append(
        para(
            "The chart below shows each clinical parameter's contribution to the predicted risk score. "
            "Red bars increase risk; green bars decrease risk. Values represent exact Linear SHAP "
            "decomposition of the logistic regression model coefficients.",
            style("si", fontSize=8.5, textColor=palette["dgray"], leading=13, spaceAfter=6),
        )
    )

    if shap_chart_b64:
        img_buf = io.BytesIO(base64.b64decode(shap_chart_b64))
        chart_img = RLImage(img_buf, width=width * 0.92, height=5.5 * cm)
        chart_wrap = Table([[chart_img]], colWidths=[width])
        chart_wrap.setStyle(
            TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.5, palette["lgray2"]),
                ("ROWPADDING", (0, 0), (-1, -1), 6),
            ])
        )
        story.append(chart_wrap)
    story.append(Spacer(1, 0.4 * cm))

    rf_list = explanation.get("risk_factors", [])
    pf_list = explanation.get("protective_factors", [])
    if rf_list or pf_list:
        story.append(para("Key Clinical Factors Driving the Prediction", sec_s))
        story.append(hr())
        col_header = Table(
            [[
                para("▲  Risk-Elevating Factors", style("rfh", fontSize=9.5, fontName="Helvetica-Bold", textColor=palette["red"])),
                para("▼  Protective Factors", style("pfh", fontSize=9.5, fontName="Helvetica-Bold", textColor=palette["green"])),
            ]],
            colWidths=[width / 2 - 0.2 * cm, width / 2 - 0.2 * cm],
        )
        col_header.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (0, 0), palette["lred"]),
                ("BACKGROUND", (1, 0), (1, 0), palette["lgreen"]),
                ("ROWPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("BOX", (0, 0), (0, 0), 0.5, colors.HexColor("#fca5a5")),
                ("BOX", (1, 0), (1, 0), 0.5, colors.HexColor("#86efac")),
            ])
        )
        story.append(col_header)
        story.append(Spacer(1, 0.12 * cm))

        small_s = style("sm", fontSize=8, textColor=palette["dgray"], leading=12)
        imp_r_s = style("ir", fontSize=8, fontName="Helvetica-Bold", textColor=palette["red"])
        imp_g_s = style("ig", fontSize=8, fontName="Helvetica-Bold", textColor=palette["green"])

        for i in range(max(len(rf_list), len(pf_list))):
            rf_cell = pf_cell = para("", small_s)
            if i < len(rf_list):
                f = rf_list[i]
                pct = round(abs(f["impact"]) * 100, 2)
                rf_cell = Table(
                    [
                        [para(f"<b>{f['label']}</b>  ·  {f['value']}", style(f"rl{i}", fontSize=8.5, fontName="Helvetica-Bold", textColor=palette["red"])), para(f"+{pct}%", imp_r_s)],
                        [para(f["explanation"], small_s), ""],
                    ],
                    colWidths=[width / 2 - 2.2 * cm, 1.8 * cm],
                )
                rf_cell.setStyle(TableStyle([("SPAN", (0, 1), (1, 1)), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff5f5")), ("ROWPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 8), ("BOX", (0, 0), (-1, -1), 0.3, colors.HexColor("#fca5a5"))]))

            if i < len(pf_list):
                f = pf_list[i]
                pct = round(abs(f["impact"]) * 100, 2)
                pf_cell = Table(
                    [
                        [para(f"<b>{f['label']}</b>  ·  {f['value']}", style(f"pl{i}", fontSize=8.5, fontName="Helvetica-Bold", textColor=palette["green"])), para(f"-{pct}%", imp_g_s)],
                        [para(f["explanation"], small_s), ""],
                    ],
                    colWidths=[width / 2 - 2.2 * cm, 1.8 * cm],
                )
                pf_cell.setStyle(TableStyle([("SPAN", (0, 1), (1, 1)), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f0fdf4")), ("ROWPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 8), ("BOX", (0, 0), (-1, -1), 0.3, colors.HexColor("#86efac"))]))

            row_t = Table([[rf_cell, pf_cell]], colWidths=[width / 2, width / 2])
            row_t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
            story.append(row_t)
            story.append(Spacer(1, 0.1 * cm))
        story.append(Spacer(1, 0.35 * cm))

    story.append(para("Overall Clinical Assessment", sec_s))
    story.append(hr())
    assess_t = Table(
        [[para(explanation.get("overall_assessment", ""), style("oa", fontSize=9.5, textColor=palette["gray"], leading=15, alignment=TA_JUSTIFY))]],
        colWidths=[width],
    )
    assess_t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), palette["lblue2"]), ("ROWPADDING", (0, 0), (-1, -1), 12), ("BOX", (0, 0), (-1, -1), 0.8, palette["blue"]), ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 14)]))
    story.append(assess_t)
    story.append(Spacer(1, 0.4 * cm))

    story.append(para("Clinical Recommendations", sec_s))
    story.append(hr())
    if prob > 0.7:
        recs = [
            ("Urgent Cardiology Referral", "Schedule consultation within 1–2 weeks for comprehensive cardiac evaluation."),
            ("Coronary Angiography", "Consider invasive coronary evaluation based on stress test and imaging findings."),
            ("Medication Optimisation", "Review antiplatelet, statin, and antihypertensive therapy with prescribing physician."),
            ("Lifestyle Modification", "Structured cardiac rehabilitation, low-fat diet, aerobic activity as tolerated."),
            ("Risk Factor Control", "Target BP <130/80 mmHg, LDL <70 mg/dL, fasting glucose <100 mg/dL."),
        ]
    elif prob > 0.4:
        recs = [
            ("Cardiology Consultation", "Outpatient cardiology review within 4–6 weeks recommended."),
            ("Diagnostic Workup", "Consider stress ECG or echocardiogram for further risk stratification."),
            ("Lipid & BP Management", "Optimise statin therapy; target BP <130/80 mmHg."),
            ("Lifestyle Modification", "Mediterranean diet, aerobic exercise 150 min/week, smoking cessation."),
            ("Repeat Assessment", "Repeat cardiovascular risk assessment in 3–6 months."),
        ]
    else:
        recs = [
            ("Routine Follow-up", "Annual cardiovascular risk review with primary care physician."),
            ("Preventive Health Practices", "Maintain healthy weight, regular exercise, heart-healthy diet."),
            ("Lipid & Glucose Monitoring", "Repeat fasting lipid panel and glucose in 12 months."),
            ("Blood Pressure Monitoring", "Regular home BP monitoring; target <120/80 mmHg."),
            ("Lifestyle Maintenance", "Continue current healthy lifestyle; avoid smoking and excess alcohol."),
        ]

    rec_data = [["#", "Recommendation", "Action"]]
    for idx, (title, detail) in enumerate(recs, 1):
        rec_data.append([
            para(f"<b>{idx}</b>", style(f"ri{idx}", fontSize=9, fontName="Helvetica-Bold", textColor=palette["white"])),
            para(f"<b>{title}</b>", style(f"rt{idx}", fontSize=8.5, fontName="Helvetica-Bold", textColor=palette["navy"])),
            para(detail, style(f"rd{idx}", fontSize=8.5, textColor=palette["gray"], leading=13)),
        ])

    rec_t = Table(rec_data, colWidths=[0.7 * cm, 5 * cm, width - 5.7 * cm])
    rec_style = [
        ("BACKGROUND", (0, 0), (-1, 0), palette["teal"]),
        ("TEXTCOLOR", (0, 0), (-1, 0), palette["white"]),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("ROWPADDING", (0, 0), (-1, -1), 7),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [palette["white"], palette["lteal"]]),
        ("GRID", (0, 0), (-1, -1), 0.3, palette["lgray2"]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
    ]
    for i in range(1, len(rec_data)):
        rec_style.append(("BACKGROUND", (0, i), (0, i), palette["teal"]))
    rec_t.setStyle(TableStyle(rec_style))
    story.append(rec_t)
    story.append(Spacer(1, 0.4 * cm))

    story.append(para("Model & Methodology Information", sec_s))
    story.append(hr())
    model_data = [
        ["Algorithm", "Logistic Regression (scikit-learn)", "Dataset", "Cleveland Heart Disease (UCI ML Repository)"],
        ["Training Size", f"{metadata['n_samples']} samples", "Accuracy", f"{metadata['lr_accuracy']*100:.1f}%"],
        ["AUC-ROC", f"{metadata['lr_auc']:.4f}", "XAI Method", "Linear SHAP (exact gradient decomposition)"],
        ["Features Used", "13 clinical parameters", "Risk Cutoff", "Probability > 50% = Positive prediction"],
    ]
    md_rows = [
        [
            para(f"<b>{row[0]}</b>", style(f"mk{row[0]}", fontSize=8.5, fontName="Helvetica-Bold", textColor=palette["navy"])),
            para(row[1], style(f"mv{row[0]}", fontSize=8.5, textColor=palette["gray"])),
            para(f"<b>{row[2]}</b>", style(f"mk2{row[0]}", fontSize=8.5, fontName="Helvetica-Bold", textColor=palette["navy"])),
            para(row[3], style(f"mv2{row[0]}", fontSize=8.5, textColor=palette["gray"])),
        ]
        for row in model_data
    ]
    md_t = Table(md_rows, colWidths=[3.5 * cm, 5.5 * cm, 3 * cm, width - 12 * cm])
    md_t.setStyle(TableStyle([("ROWPADDING", (0, 0), (-1, -1), 6), ("ROWBACKGROUNDS", (0, 0), (-1, -1), [palette["white"], palette["lgray"]]), ("GRID", (0, 0), (-1, -1), 0.3, palette["lgray2"]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(md_t)
    story.append(Spacer(1, 0.35 * cm))

    disc_t = Table(
        [[para(
            "⚠  Medical Disclaimer:  This report is generated by an AI-based predictive system for "
            "informational and research purposes only. It does not constitute a clinical diagnosis "
            "or medical advice. All predictions should be interpreted by a qualified healthcare "
            f"professional before any clinical decision is made.  |  Generated by CardioXAI  ·  {now}",
            style("disc", fontSize=7.5, textColor=palette["mgray"], leading=12, alignment=TA_JUSTIFY),
        )]],
        colWidths=[width],
    )
    disc_t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), palette["lgray"]), ("BOX", (0, 0), (-1, -1), 0.4, palette["lgray2"]), ("ROWPADDING", (0, 0), (-1, -1), 8), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12)]))
    story.append(disc_t)

    doc.build(story)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
