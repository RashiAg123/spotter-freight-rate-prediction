from pathlib import Path
import json
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
A = json.loads((ROOT / "outputs" / "analysis.json").read_text())
D, V = A["development"], A["validation"]
selected = A["selected"]
best = A["metrics"][selected]
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="BodyCopy", fontName="Helvetica", fontSize=10.5, leading=15, spaceAfter=8, textColor=colors.HexColor("#243745")))
styles.add(ParagraphStyle(name="Section", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.HexColor("#064A56"), spaceBefore=10, spaceAfter=7))
styles.add(ParagraphStyle(name="Kicker", fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#176B75"), spaceAfter=10))
styles.add(ParagraphStyle(name="CoverTitle", fontName="Helvetica-Bold", fontSize=30, leading=34, textColor=colors.HexColor("#153644"), spaceAfter=12))
story = []

def para(text):
    story.append(Paragraph(text, styles["BodyCopy"]))

def heading(text):
    story.append(Paragraph(text, styles["Section"]))

def table(rows, widths):
    t = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTNAME", (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE", (0,0), (-1,-1), 9.5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#F0F5F5"), colors.white]),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

def chart(name, width=490):
    image = Image(str(ROOT / "outputs" / "charts" / name))
    image.drawHeight *= width / image.drawWidth
    image.drawWidth = width
    story.append(image)
    story.append(Spacer(1, 8))

def page(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#C5D8DB"))
    canvas.line(48, 42, A4[0]-48, 42)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#455A60"))
    canvas.drawString(48, 29, "SPOTTER  /  FREIGHT RATE ML ASSESSMENT")
    canvas.drawRightString(A4[0]-48, 29, str(doc.page))

story.append(Paragraph("MACHINE LEARNING ENGINEER  /  TECHNICAL ASSESSMENT", styles["Kicker"]))
story.append(Paragraph("Freight rate prediction", styles["CoverTitle"]))
heading("Executive summary")
para(f"Selected <b>{selected}</b> on a forward-looking September–October holdout. The model achieved MAE USD {best['MAE']:,.2f}, RMSE USD {best['RMSE']:,.2f}, and R² {best['R2']:.4f}. It was refitted on all {D['rows']:,} development loads and used for all {V['rows']:,} final validation loads and the 31 fixed December dates.")
heading("Problem definition")
para("Predict the continuous posted load rate in dollars using information available at prediction time. The supplied scorer checks positive finite predictions, required IDs and the fixed December scenario. Spotter computes final metrics after submission, so local metrics are based exclusively on labeled development data.")
heading("Dataset overview")
table([["Dataset", "Rows", "Coverage", "Target"],
       ["Development", f"{D['rows']:,}", f"{D['date_min']} to {D['date_max']}", "posted_rate"],
       ["Final validation", f"{V['rows']:,}", f"{V['date_min']} to {V['date_max']}", "Unavailable"],
       ["December scenario", "31", "2025-12-01 to 2025-12-31", "Unavailable"]], [130,65,205,90])
para("Development has 14 columns and final validation has 13. Pickup, delivery and equipment are categorical. Distance, weight, coordinates, market index and quote signal are numeric. Date is a calendar field and load_id is a unique identifier.")
heading("Chronological validation")
para(f"Train used {A['train_rows']:,} loads ({A['train_dates'][0]} to {A['train_dates'][1]}); holdout used {A['holdout_rows']:,} loads ({A['holdout_dates'][0]} to {A['holdout_dates'][1]}). This simulates forecasting into the later November–December period while avoiding future information during fitting. All models shared the same split.")
story.append(PageBreak())
heading("Exploratory findings")
para(f"Rates are positively skewed (median USD {D['numeric_summary']['posted_rate']['50%']:,.2f}, mean USD {D['numeric_summary']['posted_rate']['mean']:,.2f}, maximum USD {D['numeric_summary']['posted_rate']['max']:,.2f}). Distance has Pearson correlation {A['distance_target_correlation']:.3f} with rate. Extreme high rates are retained to preserve the real evaluation distribution; the upper IQR fence flags {A['target_iqr_high_outliers']:,} observations.")
chart("eda_distribution.png")
para(f"Development contains {D['unique']['pickup']} pickup cities and {D['unique']['delivery']} delivery cities, with {D['unique']['equipment']} equipment categories. Final validation contains {len(A['unseen_pickups'])} previously unseen pickup and {len(A['unseen_deliveries'])} delivery cities. Market index mean shifts from {D['numeric_summary']['market_index']['mean']:.3f} to {V['numeric_summary']['market_index']['mean']:.3f}.")
chart("eda_time_shift.png")
story.append(PageBreak())
heading("Data quality and preprocessing")
table([["Issue", "Development", "Final validation"],
       ["Missing weight", D["missing"]["weight"], V["missing"]["weight"]],
       ["Nonpositive weight", D["invalid_weight"], V["invalid_weight"]],
       ["Missing market index", D["missing"]["market_index"], V["missing"]["market_index"]],
       ["Duplicate rows", D["duplicates"], V["duplicates"]],
       ["Duplicate rows excluding load_id", D["duplicate_without_id"], V["duplicate_without_id"]]], [250,120,120])
para("Weight values at or below zero are invalid and converted to missing. Numeric features receive training-fold medians and missingness indicators. Categorical features receive a most-frequent imputer and ordinal encoding with an explicit unknown value (-1). The ordinal encoding allows compact tree input, though its arbitrary category order may affect split efficiency.")
para("The predictor uses pickup, delivery, equipment, distance, weight and calendar sine/cosine encodings for weekday and annual phase. Annual phase supports seasonal continuity, including around year-end. The reusable scikit-learn pipeline fits all learned transformations on training data only.")
para("IDs and the target are excluded. Quote signal is a potential target proxy with undocumented timing. Market index, quote signal and coordinates are absent in the December input; excluding them ensures one consistent feature contract for both submission tasks. No final validation labels are available or used.")
heading("Models compared")
para("The median dummy regressor establishes a naive benchmark. Extra Trees captures nonlinear interactions with randomized trees, 120 estimators and minimum leaf size 12. Histogram gradient boosting uses absolute-error loss, 240 iterations, 31 leaves and regularization. Both are reproducible and use restrained settings.")
rows = [["Model", "MAE ($)", "RMSE ($)", "R²"]]
for name, result in A["metrics"].items():
    rows.append([name + (" *" if name == selected else ""), f"{result['MAE']:,.2f}", f"{result['RMSE']:,.2f}", f"{result['R2']:.4f}"])
table(rows, [205,95,105,85])
para(f"* Selected: {selected}. Lowest holdout MAE provides the selection rule. RMSE highlights sensitivity to large errors, and R² measures variance explained. The scorer does not specify a public numeric metric.")
story.append(PageBreak())
heading("Final predictions and December chart")
para("Refitted the selected pipeline on all development rows. Final predictions were mapped by load_id into the original template in its original order. The same pipeline predicted the supplied December rows, varying date only. The unmodified scorer validated both CSVs and generated the chart below.")
chart("candidate_december.png")
para("Fixed scenario: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb, with one predicted value for each day in December 2025.")
heading("Limitations and improvements")
para("The final period is out of time and includes unseen cities. Calendar patterns are learned from less than a full year, so December seasonality is uncertain. Unknown cities share a single encoded value. The common feature contract omits market conditions and signal values; with confirmed inference-time availability, a future model could evaluate their benefit using separate forward folds.")
para("More labeled months, reliable geographic information for all scenarios, and rolling-origin validation could improve generalization. Monitor errors by lane, mileage and equipment, and investigate extreme observed rates before applying stronger outlier handling.")
doc = SimpleDocTemplate(str(ROOT / "reports" / "ML_Engineer_Assessment_Report.pdf"), pagesize=A4, leftMargin=48, rightMargin=48, topMargin=46, bottomMargin=56, title="Freight Rate ML Assessment")
doc.build(story, onFirstPage=page, onLaterPages=page)
print("Report created")
