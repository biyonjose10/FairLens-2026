from fpdf import FPDF
from datetime import datetime
import io
import re
from badge_generator import generate_certified_badge


class BiasReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(26, 26, 46)
        self.cell(0, 10, "FairLens - AI Bias Audit Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Confidential",
                  align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(4)
        self.set_draw_color(200, 200, 200)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()} | FairLens - Google Solution Challenge 2026", align="C")

    def section_title(self, title):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(26, 26, 46)
        self.set_fill_color(240, 244, 255)
        self.cell(0, 8, f"  {title}", fill=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def metric_row(self, name, value, biased, description):
        self.set_font("Helvetica", "B", 10)
        status = "BIASED" if biased else "OK"
        r, g, b = (220, 38, 38) if biased else (22, 163, 74)
        self.set_text_color(r, g, b)
        self.cell(6, 7, "")
        self.set_text_color(40, 40, 40)
        self.cell(90, 7, name)
        self.cell(30, 7, str(value))
        self.set_text_color(r, g, b)
        self.cell(25, 7, status, new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(6, 5, "")
        self.cell(0, 5, description, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)


def generate_pdf_report(audit_result, domain, gemini_text=None, mitigation_result=None):
    pdf = BiasReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_margins(10, 10, 10)

    # Summary banner
    score = audit_result['model_bias_score']
    r, g, b = (220, 38, 38) if score > 60 else (234, 88, 12) if score > 30 else (22, 163, 74)
    pdf.set_fill_color(r, g, b)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13)
    risk = "HIGH RISK" if score > 60 else "MEDIUM RISK" if score > 30 else "LOW RISK"
    pdf.cell(0, 12, f"  Overall Bias Score: {score}%  |  {risk}", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    if score <= 30:
        svg_bytes = generate_certified_badge(
            audit_result['fairness_score'], domain, audit_result['sensitive_col']
        )
        # Centered compact: 120mm wide, x=45 centres it on the 210mm A4 page
        pdf.image(io.BytesIO(svg_bytes), x=45, w=120)
        pdf.ln(5)

    # Audit config
    pdf.section_title("Audit Configuration")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    config_items = [
        ("Domain", domain),
        ("Sensitive Attribute", audit_result['sensitive_col']),
        ("Decision Column", audit_result['label_col']),
        ("Total Records", str(audit_result['total_samples'])),
        ("Groups Analyzed", ", ".join(audit_result['groups'])),
    ]
    for label, val in config_items:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(55, 6, f"  {label}:")
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, val, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Fairness metrics
    pdf.section_title("Fairness Metrics (AI Model Predictions)")
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(6, 6, "")
    pdf.cell(90, 6, "METRIC")
    pdf.cell(30, 6, "VALUE")
    pdf.cell(0, 6, "STATUS", new_x="LMARGIN", new_y="NEXT")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(2)

    for m in audit_result['model_metrics'].values():
        if 'name' in m:
            pdf.metric_row(m['name'], m['value'], m['biased'], m.get('description', ''))

    pdf.ln(3)

    # Group statistics
    pdf.section_title("Group Outcome Statistics")
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(6, 6, "")
    pdf.cell(50, 6, "GROUP")
    pdf.cell(30, 6, "COUNT")
    pdf.cell(50, 6, "HISTORICAL RATE")
    pdf.cell(0, 6, "MODEL RATE", new_x="LMARGIN", new_y="NEXT")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(2)

    for group, stats in audit_result['group_statistics'].items():
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(6, 6, "")
        pdf.cell(50, 6, str(group))
        pdf.cell(30, 6, str(stats['count']))
        pdf.cell(50, 6, f"{stats['historical_positive_rate']*100:.1f}%")
        pdf.cell(0, 6, f"{stats.get('model_positive_rate', 0)*100:.1f}%", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Gemini analysis
    if gemini_text:
        pdf.section_title("AI-Powered Analysis (Gemini)")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(40, 40, 40)
        clean_text = gemini_text.replace("**", "").replace("*", "").replace("#", "")
        clean_text = (clean_text
            .replace("—", "-").replace("–", "-")
            .replace("‘", "'").replace("’", "'")
            .replace("“", '"').replace("”", '"')
            .encode("latin-1", errors="replace").decode("latin-1"))
        pdf.multi_cell(0, 5, clean_text)
        pdf.ln(3)

    # Mitigation results
    if mitigation_result:
        pdf.section_title("Mitigation Results (After Resampling)")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(40, 40, 40)
        before = audit_result['model_bias_score']
        after = mitigation_result['model_bias_score']
        pdf.cell(0, 6, f"  Bias score before: {before}%    After: {after}%    "
                        f"Improvement: {before - after:.1f} points", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        for m in mitigation_result['model_metrics'].values():
            if 'name' in m:
                pdf.metric_row(m['name'], m['value'], m['biased'], m.get('description', ''))

    # Output to bytes
    output = io.BytesIO()
    pdf_bytes = pdf.output()
    output.write(pdf_bytes)
    output.seek(0)
    return output
