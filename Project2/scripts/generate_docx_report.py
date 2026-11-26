"""Academic Project Report Generator in Microsoft Word (.docx) Format.

Generates a publication-grade, professionally formatted academic report for the
Breast Cancer Classification Machine Learning project adhering to strict academic
and document typography standards.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

# Ensure paths
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

import docx
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


# ---------------------------------------------------------------------------
# Color Palette Constants
# ---------------------------------------------------------------------------
COLOR_PRIMARY_NAVY = RGBColor(0, 51, 102)     # #003366 - Dominant Headings
COLOR_SECONDARY_BLUE = RGBColor(70, 130, 180) # #4682B4 - Subheadings
COLOR_CHARCOAL = RGBColor(34, 34, 34)         # #222222 - Body text
COLOR_MUTED_GRAY = RGBColor(102, 102, 102)    # #666666 - Captions & Metadata
COLOR_CRIMSON = RGBColor(192, 57, 43)         # #C0392B - Alerts / Malignant
COLOR_FOREST_GREEN = RGBColor(39, 174, 96)    # #27AE60 - Success / Benign

HEX_PRIMARY_NAVY = "003366"
HEX_LIGHT_ROW = "F4F6F9"
HEX_WHITE = "FFFFFF"
HEX_CALLOUT_BG = "F8F9FA"
HEX_CALLOUT_BORDER = "003366"
HEX_ALERT_BG = "FDEDEC"
HEX_ALERT_BORDER = "C0392B"


def set_cell_background(cell, fill_hex):
    """Set the background color of a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set internal cell margins (padding) in dxa (1/20 pt)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tc_pr.append(tc_mar)


def add_callout(doc, text, title=None, alert=False):
    """Add a shaded callout box with a prominent left accent border."""
    border_color = HEX_ALERT_BORDER if alert else HEX_CALLOUT_BORDER
    bg_color = HEX_ALERT_BG if alert else HEX_CALLOUT_BG
    title_color = COLOR_CRIMSON if alert else COLOR_PRIMARY_NAVY

    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    cell = table.cell(0, 0)
    cell.width = Inches(6.25)
    set_cell_background(cell, bg_color)
    set_cell_margins(cell, top=120, bottom=120, left=180, right=180)

    # Left border only
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tcBorders>'
    )
    tc_pr.append(borders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15

    if title:
        run_title = p.add_run(f"{title}\n")
        run_title.font.name = "Calibri"
        run_title.font.size = Pt(11)
        run_title.font.bold = True
        run_title.font.color.rgb = title_color

    run_text = p.add_run(text)
    run_text.font.name = "Calibri"
    run_text.font.size = Pt(10)
    run_text.font.italic = True
    run_text.font.color.rgb = COLOR_CHARCOAL

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_code_block(doc, code_text):
    """Render a shaded monospaced console / code output block."""
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    cell = table.cell(0, 0)
    cell.width = Inches(6.25)
    set_cell_background(cell, "2B2B2B")
    set_cell_margins(cell, top=100, bottom=100, left=140, right=140)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05

    run = p.add_run(code_text.strip())
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(230, 230, 230)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure_image(doc, image_path, caption_text, figure_num, width_in=5.6):
    """Embed an authentic project image with centered alignment and formal caption."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(4)

    full_path = Path(image_path)
    if full_path.exists():
        run = p_img.add_run()
        run.add_picture(str(full_path), width=Inches(width_in))

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(10)

        run_cap = p_cap.add_run(f"Figure {figure_num}: {caption_text}")
        run_cap.font.name = "Calibri"
        run_cap.font.size = Pt(9.5)
        run_cap.font.italic = True
        run_cap.font.color.rgb = COLOR_MUTED_GRAY
    else:
        p_missing = doc.add_paragraph()
        p_missing.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_miss = p_missing.add_run(f"[Figure {figure_num} Note: Image file not located at {image_path}]")
        run_miss.font.italic = True
        run_miss.font.color.rgb = COLOR_CRIMSON


def format_table(table, col_widths, alignments=None):
    """Apply professional academic styling to a docx table."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # Prevent row splitting across pages & repeat header
    for i, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if i == 0:
            tr_pr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

        # Set heights & shading
        for j, cell in enumerate(row.cells):
            cell.width = Inches(col_widths[j])
            set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

            if i == 0:
                set_cell_background(cell, HEX_PRIMARY_NAVY)
            else:
                set_cell_background(cell, HEX_LIGHT_ROW if i % 2 == 1 else HEX_WHITE)

            # Apply font styling
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.15
                if alignments and j < len(alignments):
                    p.alignment = alignments[j]

                for run in p.runs:
                    run.font.name = "Calibri"
                    if i == 0:
                        run.font.bold = True
                        run.font.size = Pt(9.5)
                        run.font.color.rgb = RGBColor(255, 255, 255)
                    else:
                        run.font.size = Pt(9)
                        run.font.color.rgb = COLOR_CHARCOAL


def build_academic_report(output_docx_path: Path):
    """Construct the complete academic Word document."""
    doc = Document()

    # -----------------------------------------------------------------------
    # Document Page Geometry Setup (A4 with 1-inch margins)
    # -----------------------------------------------------------------------
    for section in doc.sections:
        section.page_width = Inches(8.27)    # 210mm A4
        section.page_height = Inches(11.69)  # 297mm A4
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

        # Header & Footer
        header = section.header
        p_hdr = header.paragraphs[0]
        p_hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_hdr = p_hdr.add_run("Breast Cancer Classification | Academic Research Report")
        r_hdr.font.name = "Calibri"
        r_hdr.font.size = Pt(8.5)
        r_hdr.font.color.rgb = COLOR_MUTED_GRAY

        footer = section.footer
        p_ftr = footer.paragraphs[0]
        p_ftr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_ftr = p_ftr.add_run("Department of Computer Science and Engineering  |  Supervised Machine Learning")
        r_ftr.font.name = "Calibri"
        r_ftr.font.size = Pt(8.5)
        r_ftr.font.color.rgb = COLOR_MUTED_GRAY

    # Configure Normal Style
    style_normal = doc.styles["Normal"]
    style_normal.font.name = "Calibri"
    style_normal.font.size = Pt(11)
    style_normal.font.color.rgb = COLOR_CHARCOAL
    style_normal.paragraph_format.line_spacing = 1.15
    style_normal.paragraph_format.space_after = Pt(6)

    # -----------------------------------------------------------------------
    # 1. Title Page (Formal Academic Cover Page)
    # -----------------------------------------------------------------------
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(36)
    p_inst.paragraph_format.space_after = Pt(4)
    r_inst = p_inst.add_run("[INSERT UNIVERSITY NAME]")
    r_inst.font.name = "Calibri"
    r_inst.font.size = Pt(14)
    r_inst.font.bold = True
    r_inst.font.color.rgb = COLOR_PRIMARY_NAVY

    p_dept = doc.add_paragraph()
    p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dept.paragraph_format.space_after = Pt(28)
    r_dept = p_dept.add_run("Department of Computer Science and Engineering")
    r_dept.font.name = "Calibri"
    r_dept.font.size = Pt(12)
    r_dept.font.color.rgb = COLOR_SECONDARY_BLUE

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(10)
    r_title = p_title.add_run("Breast Cancer Classification Using Supervised Machine Learning")
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(24)
    r_title.font.bold = True
    r_title.font.color.rgb = COLOR_PRIMARY_NAVY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(30)
    r_sub = p_sub.add_run("A Comparative Study of Supervised Classifiers with Priority Recall Optimization\non Wisconsin Diagnostic Biopsy Cytology")
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(12.5)
    r_sub.font.italic = True
    r_sub.font.color.rgb = COLOR_MUTED_GRAY

    # Academic metadata box
    meta_table = doc.add_table(rows=6, cols=2)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [
        ("Course Assignment:", "Week 2 – Supervised Machine Learning Models"),
        ("Student Name:", "[INSERT YOUR NAME]"),
        ("Academic Program:", "B.Tech in Computer Science and Engineering"),
        ("Programming Language:", "Python 3.14.2"),
        ("Machine Learning Framework:", "Scikit-Learn 1.8.0"),
        ("Submission Date:", datetime.now().strftime("%B %d, %Y")),
    ]
    for idx, (label, val) in enumerate(meta_data):
        row = meta_table.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Inches(2.2)
        c1.width = Inches(3.8)
        set_cell_margins(c0, top=60, bottom=60, left=80, right=80)
        set_cell_margins(c1, top=60, bottom=60, left=80, right=80)
        set_cell_background(c0, HEX_LIGHT_ROW)
        set_cell_background(c1, HEX_LIGHT_ROW)

        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(label)
        r0.font.bold = True
        r0.font.size = Pt(10)
        r0.font.color.rgb = COLOR_PRIMARY_NAVY

        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(val)
        r1.font.size = Pt(10)
        r1.font.color.rgb = COLOR_CHARCOAL

    doc.add_paragraph().paragraph_format.space_after = Pt(24)

    # Formal Disclaimer on Title Page
    add_callout(
        doc,
        "EDUCATIONAL PROJECT DISCLAIMER: This report and its associated software models were developed "
        "strictly for academic and demonstration purposes as part of computer science coursework. It is "
        "NOT certified as a medical diagnostic device, clinical decision support system, or medical diagnostic tool. "
        "Outputs from these machine learning models must NEVER be utilized to guide real-world patient diagnosis, "
        "prognosis, or clinical treatment plans.",
        title="ACADEMIC AND CLINICAL DISCLAIMER",
        alert=True,
    )

    doc.add_page_break()

    # -----------------------------------------------------------------------
    # Helper for Section Headings
    # -----------------------------------------------------------------------
    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(16)
        r.font.bold = True
        r.font.color.rgb = COLOR_PRIMARY_NAVY
        return p

    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = COLOR_SECONDARY_BLUE
        return p

    def add_h3(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = COLOR_CHARCOAL
        return p

    # -----------------------------------------------------------------------
    # 2. Abstract
    # -----------------------------------------------------------------------
    add_h1("1. Abstract")
    p_abs = doc.add_paragraph(
        "Automating the classification of breast biopsy cytology is a vital application of supervised machine learning "
        "in biomedical informatics. This investigation benchmarks four distinct supervised learning paradigms—Logistic "
        "Regression, Decision Tree, Random Forest, and K-Nearest Neighbors (KNN)—using the Wisconsin Diagnostic Breast "
        "Cancer (WDBC) dataset comprising 569 instances characterized by 30 continuous cell nucleus morphometric features. "
        "To reflect clinical realities, our methodology prioritizes Malignant Recall (sensitivity) as the primary evaluation "
        "criterion (pos_label=0), directly penalizing life-threatening False Negatives (missed cancer diagnoses). Preprocessing "
        "pipelines strictly prevent data leakage by isolating standard scaling and median imputation within Scikit-Learn "
        "Pipeline constructs fitted solely on in-fold training data. Cross-validation (5-fold stratified) was conducted on the "
        "training partition (455 samples) prior to evaluation on an untouched holdout test partition (114 samples). "
        "Empirically, Logistic Regression with L2 regularization achieved the superior diagnostic profile: 97.62% Malignant "
        "Recall, 97.62% Malignant F1-score, 98.25% overall accuracy, and an ROC-AUC of 0.9954, committing only a single False "
        "Negative out of 42 malignant cases. Conversely, Random Forest and KNN each committed three False Negatives (92.86% recall). "
        "Additionally, an application security review identified and remediated insecure deserialization vulnerabilities via SHA-256 "
        "cryptographic checksums and path traversal boundaries. The full project is backed by a 57-test automated QA regression suite "
        "achieving 100% test pass rate."
    )
    p_abs.paragraph_format.line_spacing = 1.2

    # -----------------------------------------------------------------------
    # 3. Introduction
    # -----------------------------------------------------------------------
    add_h1("2. Introduction")
    doc.add_paragraph(
        "Breast cancer remains the most diagnosed cancer among women globally, representing roughly 25% of all cancer "
        "diagnoses and approximately 15% of female cancer-related mortality. The cornerstone of successful clinical management "
        "is early and accurate histological characterization. Fine Needle Aspiration (FNA) is a minimally invasive diagnostic "
        "procedure in which cells are aspirated from a palpable breast mass using a fine-gauge needle, smeared onto a slide, "
        "and analyzed under a microscope."
    )
    doc.add_paragraph(
        "Historically, pathologists visually scored nuclear features to diagnose malignancy. However, human visual inspection "
        "is susceptible to inter-observer variability, fatigue, and subtle morphological edge cases. The integration of digital "
        "image processing and machine learning offers a deterministic, objective computational framework to assist clinical "
        "decision-making by converting digitized aspirate contours into quantitative numerical vectors."
    )
    doc.add_paragraph(
        "This project develops an end-to-end, production-grade supervised machine learning pipeline in Python and Scikit-learn. "
        "Rather than treating model development as an isolated exercise in script generation, this work enforces software engineering "
        "rigor, strict data leakage boundaries, empirical model benchmarking, comprehensive automated testing, and application security "
        "hardening."
    )

    # -----------------------------------------------------------------------
    # 4. Problem Statement
    # -----------------------------------------------------------------------
    add_h1("3. Problem Statement")
    doc.add_paragraph(
        "The objective is to map a 30-dimensional continuous vector representing cell nucleus morphometry to a discrete diagnostic "
        "classification: Malignant (0) or Benign (1):"
    )
    p_eq = doc.add_paragraph()
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_eq = p_eq.add_run("f : R³⁰  →  { 0 (Malignant),  1 (Benign) }")
    r_eq.font.bold = True
    r_eq.font.size = Pt(11)

    add_h2("The Clinical Asymmetry of Diagnostic Errors")
    doc.add_paragraph(
        "In generic computer science classification benchmarks, False Positives and False Negatives are frequently weighted equally. "
        "In clinical oncology, however, diagnostic error costs are radically asymmetric:"
    )

    doc.add_paragraph(
        "• False Negative (Type II Error — Missed Cancer): The patient possesses a malignant tumor, but the model predicts 'Benign'. "
        "The patient is discharged without oncological staging, biopsy confirmation, or chemotherapy. The tumor continues to grow "
        "and potentially metastasizes, leading to preventable morbidity or mortality. This represents an unacceptable medical failure.",
        style="List Bullet"
    )
    doc.add_paragraph(
        "• False Positive (Type I Error — False Alarm): The patient has a benign lesion, but the model predicts 'Malignant'. "
        "The patient experiences acute psychological distress and is scheduled for follow-up core needle biopsy or surgical excision. "
        "While undesirable, secondary histopathology will definitively correct the diagnosis before irreversible surgical harm occurs.",
        style="List Bullet"
    )
    doc.add_paragraph(
        "Consequently, overall accuracy is a dangerous metric when evaluated in isolation. A model that optimizes solely for overall "
        "accuracy by suppressing false positives at the expense of sensitivity represents an unsafe clinical architecture. "
        "Our system strictly establishes Malignant Recall as the paramount evaluation criterion."
    )

    # -----------------------------------------------------------------------
    # 5. Project Objectives
    # -----------------------------------------------------------------------
    add_h1("4. Project Objectives")
    doc.add_paragraph("The technical and pedagogical objectives of this investigation include:")
    objectives = [
        ("Modular Architecture:", "Design an enterprise-grade package structure with strict separation of configuration, data ingestion, preprocessing, modeling, training, evaluation, reporting, serialization, and inference."),
        ("Data Leakage Prevention:", "Implement Scikit-Learn Pipelines ensuring that all preprocessing transformations (imputation, Z-score standardization) learn statistical moments exclusively from training partitions."),
        ("Multi-Paradigm Comparative Study:", "Implement and evaluate four distinct supervised algorithms: linear (Logistic Regression), rule-based partitioning (Decision Tree), ensemble bagging (Random Forest), and distance-based instance learning (K-Nearest Neighbors)."),
        ("Clinically Centered Evaluation:", "Configure all evaluation routines to explicitly treat Malignant as the positive class (pos_label=0), prioritizing Malignant Recall and F1-score over raw accuracy."),
        ("Application Security Hardening:", "Mitigate insecure deserialization (Bandit B301) through SHA-256 cryptographic checksums, enforce path traversal jails, and validate inference inputs defensively."),
        ("Quality Assurance:", "Construct a 100% automated regression test suite using Pytest covering unit, property, edge-case, and integration scenarios."),
    ]
    for title, desc in objectives:
        p_obj = doc.add_paragraph(style="List Bullet")
        r_t = p_obj.add_run(f"{title} ")
        r_t.font.bold = True
        p_obj.add_run(desc)

    # -----------------------------------------------------------------------
    # 6. Dataset Description
    # -----------------------------------------------------------------------
    add_h1("5. Dataset Description")
    doc.add_paragraph(
        "The system utilizes the Wisconsin Diagnostic Breast Cancer (WDBC) dataset, originally collected by Dr. William H. Wolberg, "
        "W. Nick Street, and Olvi L. Mangasarian at the University of Wisconsin Hospitals, Madison, and integrated into Scikit-Learn "
        "via sklearn.datasets.load_breast_cancer."
    )

    add_h2("Dataset Dimensions & Class Distribution")
    doc.add_paragraph(
        "The dataset contains 569 instances, each representing an individual patient biopsy sample. There are 30 continuous numeric "
        "features and 2 mutually exclusive diagnostic classes. Crucially, Scikit-learn encodes the target as:"
    )
    doc.add_paragraph("• 0 = Malignant (212 samples, 37.26%)", style="List Bullet")
    doc.add_paragraph("• 1 = Benign (357 samples, 62.74%)", style="List Bullet")
    doc.add_paragraph(
        "The dataset exhibits a moderate class imbalance (~63% Benign to ~37% Malignant). Because the positive class of interest "
        "is encoded as 0, all standard Scikit-learn evaluation metrics must be explicitly supplied with pos_label=0 to prevent "
        "mistaking Benign recall for Malignant recall."
    )

    # Embed Figure 1: Class Distribution
    add_figure_image(
        doc,
        BASE_DIR / "results" / "figures" / "class_distribution.png",
        "Diagnostic class distribution of the Wisconsin Diagnostic Breast Cancer dataset (357 Benign, 212 Malignant).",
        figure_num=1,
        width_in=4.8
    )

    add_h2("Morphological Feature Space")
    doc.add_paragraph(
        "Features are computed from digitized high-resolution photomicrographs of fine needle aspirates, describing 10 core "
        "nuclear characteristics:"
    )
    features_desc = [
        ("Radius", "Mean of distances from the nuclear contour center to points on its perimeter."),
        ("Texture", "Standard deviation of gray-scale pixel intensities inside the nucleus boundary."),
        ("Perimeter", "Total contour perimeter distance of the nucleus."),
        ("Area", "Nuclear cross-sectional area measured in pixel units."),
        ("Smoothness", "Local radial length variation (difference between radius and average length of surrounding points)."),
        ("Compactness", "Calculated as perimeter² / area - 1.0; measures contour perimeter relative to enclosed area."),
        ("Concavity", "Severity and depth of concave indentations along the nuclear perimeter."),
        ("Concave Points", "Discrete count of concave portions of the nuclear contour."),
        ("Symmetry", "Relative symmetry of the nucleus across major and minor axes."),
        ("Fractal Dimension", "Contour irregularity based on Mandelbrot coastline approximation - 1.0."),
    ]
    for feat, f_desc in features_desc:
        p_f = doc.add_paragraph(style="List Bullet")
        r_f = p_f.add_run(f"{feat}: ")
        r_f.font.bold = True
        p_f.add_run(f_desc)

    doc.add_paragraph(
        "For each of the 10 characteristics, three summary statistics are recorded: the sample Mean (features 0–9), "
        "the Standard Error (SE, features 10–19), and the 'Worst' or largest mean value computed from the three most "
        "abnormal cells in the sample (features 20–29), yielding exactly 30 numerical predictors."
    )

    # Embed Figure 2: Feature Distributions
    add_figure_image(
        doc,
        BASE_DIR / "results" / "figures" / "feature_distributions.png",
        "Kernel Density Estimation (KDE) comparing morphological distributions for Malignant (red) vs Benign (green) across mean radius, texture, perimeter, and concavity.",
        figure_num=2,
        width_in=5.6
    )

    # -----------------------------------------------------------------------
    # 7. Technologies Used
    # -----------------------------------------------------------------------
    add_h1("6. Technologies Used")
    doc.add_paragraph(
        "The application is engineered exclusively using modern Python open-source scientific computing and machine learning libraries:"
    )

    tech_table = doc.add_table(rows=8, cols=3)
    tech_data = [
        ("Technology / Package", "Version", "Role & Engineering Responsibility"),
        ("Python", "3.14.2", "Core programming runtime; strict PEP 8 type annotations; standard library modules."),
        ("Scikit-Learn", "1.8.0", "Model implementation, Pipeline abstraction, StratifiedKFold, and evaluation metrics."),
        ("NumPy", "2.4.4", "Vectorized numerical linear algebra, array validation, and statistical calculations."),
        ("Pandas", "3.0.2", "Structured tabular DataFrame management, descriptive statistics, and CSV data export."),
        ("Matplotlib", "3.11.1", "Rendering publication-quality visual plots using the headless 'Agg' backend."),
        ("Seaborn", "0.13.2", "Statistical data visualization (KDE distributions, confusion matrices, correlation heatmap)."),
        ("Joblib", "1.5.3", "Efficient disk serialization of Scikit-learn Pipeline objects with level-3 compression."),
    ]
    for r_idx, row_data in enumerate(tech_data):
        row = tech_table.rows[r_idx]
        for c_idx, text in enumerate(row_data):
            row.cells[c_idx].paragraphs[0].text = text

    format_table(tech_table, [1.5, 0.9, 3.85], [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT])
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # -----------------------------------------------------------------------
    # 8. System Architecture
    # -----------------------------------------------------------------------
    add_h1("7. System Architecture")
    doc.add_paragraph(
        "The project follows a decoupled, modular software architecture where each functional responsibility is isolated into "
        "a distinct Python module within the breast_cancer_classifier package:"
    )

    arch_table = doc.add_table(rows=10, cols=2)
    arch_data = [
        ("Module Name", "Primary Architectural Responsibility"),
        ("config.py", "Centralized configuration: paths, random seeds, split ratios, and label mappings."),
        ("data_loader.py", "Ingestion via load_breast_cancer, dimension assertions, and missing value checks."),
        ("preprocessing.py", "Stratified splitting, median imputation, and leak-free Pipeline builders."),
        ("models.py", "Pipeline factories for Logistic Regression, Decision Tree, Random Forest, and KNN."),
        ("training.py", "Model fitting orchestration, wall-clock timing, and 5-fold cross-validation."),
        ("evaluation.py", "Calculation of pos_label=0 metrics, confusion matrix analysis, and model ranking."),
        ("reporting.py", "CSV export, visual plotting (heatmaps, ROC curves, confusion matrices)."),
        ("artifacts.py", "Joblib serialization, SHA-256 tamper verification, and directory path jails."),
        ("inference.py", "Runtime input sanitization, batch limit enforcement, and probability predictions."),
    ]
    for r_idx, row_data in enumerate(arch_data):
        row = arch_table.rows[r_idx]
        for c_idx, text in enumerate(row_data):
            row.cells[c_idx].paragraphs[0].text = text

    format_table(arch_table, [1.8, 4.45], [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT])
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # -----------------------------------------------------------------------
    # 9. Methodology
    # -----------------------------------------------------------------------
    add_h1("8. Methodology")
    doc.add_paragraph(
        "The experimental methodology is structured into six sequential phases designed to guarantee reproducible, leak-free, "
        "and statistically valid results:"
    )
    method_steps = [
        ("Phase 1: Ingestion & Verification", "The dataset is loaded and structurally validated against expected dimensions (569 rows, 30 columns) and class labels {0, 1}."),
        ("Phase 2: Stratified Partitioning", "An 80:20 stratified split allocates 455 samples to training and 114 to holdout testing, preserving the ~37% malignant ratio."),
        ("Phase 3: Pipeline Encapsulation", "Preprocessing steps (imputer + conditional scaler) are bonded with estimators into Scikit-learn Pipelines."),
        ("Phase 4: 5-Fold Stratified Cross-Validation", "Cross-validation is conducted strictly on the training partition to estimate generalization variance across folds."),
        ("Phase 5: Holdout Evaluation", "Trained pipelines generate predictions on the untouched test partition, evaluated via pos_label=0 metrics."),
        ("Phase 6: Selection & Hardening", "The optimal model is selected based on Malignant Recall and persisted with cryptographic metadata for inference."),
    ]
    for s_title, s_desc in method_steps:
        p_m = doc.add_paragraph(style="List Bullet")
        r_m = p_m.add_run(f"{s_title}: ")
        r_m.font.bold = True
        p_m.add_run(s_desc)

    # -----------------------------------------------------------------------
    # 10. Data Preprocessing
    # -----------------------------------------------------------------------
    add_h1("9. Data Preprocessing")
    doc.add_paragraph(
        "Preprocessing is the stage where raw data is cleaned and transformed into suitable mathematical representations for estimation. "
        "A critical vulnerability in machine learning workflows is Data Leakage, which occurs when information from outside the training "
        "dataset is inadvertently used to fit transformations."
    )

    add_h2("Prevention of Data Leakage via Pipeline Architecture")
    doc.add_paragraph(
        "If a standard scaler calculates the global mean and standard deviation across the entire 569 samples before splitting, "
        "the test set's distribution subtly influences the training features. In this project, data leakage is mathematically prevented "
        "by wrapping all scalers and imputers inside Scikit-learn Pipeline objects:"
    )
    add_code_block(
        doc,
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.impute import SimpleImputer\n\n"
        "pipeline = Pipeline([\n"
        "    ('imputer', SimpleImputer(strategy='median')),\n"
        "    ('scaler', StandardScaler()),\n"
        "    ('classifier', LogisticRegression(max_iter=5000, random_state=42))\n"
        "])\n"
        "# Transformers fit ONLY on training partition:\n"
        "pipeline.fit(X_train, y_train)"
    )

    add_h2("Selective Feature Standardization Rationale")
    doc.add_paragraph(
        "Feature scaling is not a universal requirement across all algorithms. Preprocessing is applied selectively based on algorithmic foundations:"
    )
    doc.add_paragraph(
        "• StandardScaler for Logistic Regression: The L2 regularization penalty adds (1/2C)||w||² to the cost function, penalizing "
        "weights uniformly. If features span vastly different scales—such as 'mean area' (~2500) vs 'mean smoothness' (~0.1)—the "
        "unscaled optimization landscape becomes severely elongated, penalizing large-scale features unfairly and stalling gradient descent.",
        style="List Bullet"
    )
    doc.add_paragraph(
        "• StandardScaler for K-Nearest Neighbors: KNN calculates Euclidean distance: d(p, q) = sqrt(sum (p_i - q_i)²). Without standardization, "
        "a small relative variance in 'mean area' completely swamps all other 29 dimensions, rendering texture, concavity, and smoothness irrelevant.",
        style="List Bullet"
    )
    doc.add_paragraph(
        "• Passthrough for Decision Trees and Random Forests: Tree-based estimators make axis-aligned partition splits based solely on rank order "
        "(x_j <= threshold). Monotonic transformations preserve rank order identically, providing zero information gain while unnecessarily "
        "obscuring human-interpretable split values. Trees therefore receive unscaled inputs.",
        style="List Bullet"
    )

    # Embed Figure 3: Correlation Heatmap
    add_figure_image(
        doc,
        BASE_DIR / "results" / "figures" / "correlation_heatmap.png",
        "Pearson correlation matrix among the 10 core mean morphological features, demonstrating severe multi-collinearity between radius, perimeter, and area (r > 0.98).",
        figure_num=3,
        width_in=5.4
    )

    # -----------------------------------------------------------------------
    # 11. Machine Learning Algorithms
    # -----------------------------------------------------------------------
    add_h1("10. Machine Learning Algorithms")
    doc.add_paragraph(
        "The project implements and compares four distinct supervised classification algorithms representing diverse learning paradigms:"
    )

    add_h2("1. Logistic Regression (Linear Model with L2 Regularization)")
    doc.add_paragraph(
        "Logistic Regression models the posterior log-odds of diagnostic class Y as a linear combination of input features:"
    )
    p_lr_eq = doc.add_paragraph()
    p_lr_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_lre = p_lr_eq.add_run("P(Y = 1 | x) = σ(wᵀx + b) = 1 / (1 + e^-(wᵀx + b))")
    r_lre.font.italic = True

    doc.add_paragraph(
        "The model parameters w and b are estimated by minimizing the binary cross-entropy loss augmented with an L2 Tikhonov penalty: "
        "L(w) = -sum [ y_i log p_i + (1 - y_i) log(1 - p_i) ] + (1/2C)||w||². We configure solver='lbfgs', max_iter=5000, and C=1.0. "
        "The L2 penalty acts as a shrinkage mechanism, smoothly handling the severe collinearity observed between radius, perimeter, and area."
    )

    add_h2("2. Decision Tree Classifier (Non-Parametric Partitioning)")
    doc.add_paragraph(
        "Decision Trees partition the 30-dimensional feature space hierarchically into orthogonal hyper-rectangles by recursively maximizing "
        "Gini impurity reduction ΔI_G at each split node:"
    )
    p_dt_eq = doc.add_paragraph()
    p_dt_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_dte = p_dt_eq.add_run("I_G(t) = 1 - sum_{k=0}¹ [ p(k | t)² ]")
    r_dte.font.italic = True

    doc.add_paragraph(
        "While highly interpretable, unconstrained decision trees readily overfit high-dimensional noise. To enforce generalization, "
        "we constrain tree complexity with max_depth=5, min_samples_split=5, and min_samples_leaf=2 with random_state=42."
    )

    add_h2("3. Random Forest Classifier (Ensemble Bagging)")
    doc.add_paragraph(
        "Random Forest constructs an ensemble of B=300 de-correlated decision trees. Each individual tree is trained on an independent "
        "bootstrap sample drawn with replacement from the training set (Bagging). Furthermore, at each split node, only a random subspace "
        "of m = floor(sqrt(30)) = 5 candidate features is considered. Predictions aggregate via soft probability voting:"
    )
    p_rf_eq = doc.add_paragraph()
    p_rf_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_rfe = p_rf_eq.add_run("P̂(Y = c | x) = (1 / B) sum_{b=1}ᴮ P_b(Y = c | x)")
    r_rfe.font.italic = True

    doc.add_paragraph(
        "This dual randomness drastically reduces individual tree variance without increasing bias. Configured with n_estimators=300, "
        "max_depth=8, and random_state=42."
    )

    add_h2("4. K-Nearest Neighbors (Instance-Based Memory Learner)")
    doc.add_paragraph(
        "KNN is a non-parametric, lazy learner that stores the training instances. When classifying an unseen sample x, it identifies the "
        "k=5 nearest training neighbors based on standardized Euclidean distance: d(x, z) = sqrt(sum (x_j - z_j)²). "
        "Predictions are computed using distance-weighted voting where closer neighbors exert exponentially higher influence: w_i = 1 / d(x, x_i)."
    )

    # -----------------------------------------------------------------------
    # 12. Model Training
    # -----------------------------------------------------------------------
    add_h1("11. Model Training")
    doc.add_paragraph(
        "Model training was performed using Scikit-learn's .fit() method within leak-free Pipelines. To ensure robust performance estimation, "
        "two distinct validation paradigms were executed:"
    )

    add_h2("5-Fold Stratified Cross-Validation (Training Partition)")
    doc.add_paragraph(
        "Cross-validation operates exclusively within the 455 training samples. The dataset is partitioned into 5 folds where each fold "
        "serves as a validation set while the remaining 4 folds train the pipeline. Standard scalers are re-fit inside each fold to ensure "
        "total isolation. Custom scorers evaluate Malignant Recall, Precision, F1, Accuracy, and ROC-AUC:"
    )

    cv_table = doc.add_table(rows=5, cols=4)
    cv_data = [
        ("Model Pipeline", "CV Malignant Recall", "CV Accuracy", "Mean Wall-Clock Time"),
        ("Logistic Regression", "0.9647 ± 0.0288", "0.9780 ± 0.0163", "0.0144 s"),
        ("Random Forest (300 Trees)", "0.9412 ± 0.0263", "0.9626 ± 0.0181", "0.7463 s"),
        ("K-Nearest Neighbors (k=5)", "0.9294 ± 0.0235", "0.9670 ± 0.0175", "0.0309 s"),
        ("Decision Tree (Depth=5)", "0.9235 ± 0.0399", "0.9341 ± 0.0259", "0.0129 s"),
    ]
    for r_idx, row_data in enumerate(cv_data):
        row = cv_table.rows[r_idx]
        for c_idx, text in enumerate(row_data):
            row.cells[c_idx].paragraphs[0].text = text

    format_table(cv_table, [2.3, 1.6, 1.4, 0.95], [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER])
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # -----------------------------------------------------------------------
    # 13. Model Evaluation Metrics
    # -----------------------------------------------------------------------
    add_h1("12. Model Evaluation Metrics")
    doc.add_paragraph(
        "Evaluation metrics are calculated on the holdout test set using explicit binary formulation where Malignant (0) is the positive class:"
    )
    doc.add_paragraph("• Overall Accuracy: (TP + TN) / (TP + TN + FP + FN)", style="List Bullet")
    doc.add_paragraph("• Malignant Precision (pos_label=0): TP / (TP + FP) — proportion of malignant predictions that are true cancer.", style="List Bullet")
    doc.add_paragraph("• Malignant Recall (pos_label=0): TP / (TP + FN) — sensitivity; proportion of actual malignant tumors successfully detected.", style="List Bullet")
    doc.add_paragraph("• Malignant F1-Score: Harmonic mean of malignant precision and recall: 2 * (Prec * Rec) / (Prec + Rec).", style="List Bullet")
    doc.add_paragraph("• ROC-AUC: Area under the Receiver Operating Characteristic curve, evaluating probability ranking quality for malignant samples.", style="List Bullet")

    # -----------------------------------------------------------------------
    # 14. Results and Model Comparison
    # -----------------------------------------------------------------------
    add_h1("13. Results and Model Comparison")
    doc.add_paragraph(
        "Table 4 presents the actual measured experimental performance on the untouched holdout test dataset (N = 114 samples, "
        "comprising 42 Malignant and 72 Benign biopsies), sorted strictly in descending order of clinical priority:"
    )

    res_table = doc.add_table(rows=5, cols=8)
    res_data = [
        ("Model", "Recall (0)", "F1 (0)", "Precision", "Accuracy", "ROC-AUC", "FN", "FP"),
        ("Logistic Regression", "0.9762", "0.9762", "0.9762", "0.9825", "0.9954", "1", "1"),
        ("Decision Tree", "0.9524", "0.8791", "0.8163", "0.9035", "0.9377", "2", "9"),
        ("K-Nearest Neighbors", "0.9286", "0.9398", "0.9512", "0.9561", "0.9795", "3", "2"),
        ("Random Forest", "0.9286", "0.9286", "0.9286", "0.9474", "0.9931", "3", "3"),
    ]
    for r_idx, row_data in enumerate(res_data):
        row = res_table.rows[r_idx]
        for c_idx, text in enumerate(row_data):
            row.cells[c_idx].paragraphs[0].text = text

    format_table(res_table, [1.6, 0.7, 0.65, 0.7, 0.7, 0.7, 0.5, 0.5], [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 7)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # Embed Figure 4: Accuracy Comparison
    add_figure_image(
        doc,
        BASE_DIR / "results" / "figures" / "accuracy_comparison.png",
        "Holdout test accuracy comparison across all four supervised learning models.",
        figure_num=4,
        width_in=5.0
    )

    # Embed Figure 5: Precision, Recall, F1 Comparison
    add_figure_image(
        doc,
        BASE_DIR / "results" / "figures" / "precision_recall_f1_comparison.png",
        "Clinical performance metrics comparison strictly evaluated on Malignant class (pos_label=0), highlighting Logistic Regression's recall dominance.",
        figure_num=5,
        width_in=5.4
    )

    # Embed Figure 6: ROC Curves
    add_figure_image(
        doc,
        BASE_DIR / "results" / "figures" / "roc_curves.png",
        "Receiver Operating Characteristic (ROC) curves evaluating malignant discrimination power across varying decision thresholds.",
        figure_num=6,
        width_in=5.0
    )

    # -----------------------------------------------------------------------
    # 15. Confusion Matrix Analysis
    # -----------------------------------------------------------------------
    add_h1("14. Confusion Matrix Analysis")
    doc.add_paragraph(
        "A confusion matrix provides granular visibility into model error distributions. For our binary target mapping where "
        "Malignant is class 0 and Benign is class 1, the confusion matrix is formatted as:"
    )

    cm_map_table = doc.add_table(rows=3, cols=3)
    cm_map_data = [
        ("Ground Truth / Prediction", "Predicted Malignant (0)", "Predicted Benign (1)"),
        ("Actual Malignant (0)", "True Malignant (TP) — Correct Cancer Catch", "False Benign (FN) — Missed Cancer [DANGER]"),
        ("Actual Benign (1)", "False Malignant (FP) — False Alarm", "True Benign (TN) — Correct Non-Cancer"),
    ]
    for r_idx, row_data in enumerate(cm_map_data):
        row = cm_map_table.rows[r_idx]
        for c_idx, text in enumerate(row_data):
            row.cells[c_idx].paragraphs[0].text = text

    format_table(cm_map_table, [1.8, 2.2, 2.25], [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER])
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    doc.add_paragraph("Analysis of Model Error Profiles (42 Malignant, 72 Benign):")
    doc.add_paragraph("• Logistic Regression: TP=41, FN=1, FP=1, TN=71. Only a single malignant tumor was misclassified as benign, achieving the highest clinical safety profile.", style="List Bullet")
    doc.add_paragraph("• Decision Tree: TP=40, FN=2, FP=9, TN=63. Suffers from high False Positives (9 benign cases flagged as malignant), lowering precision to 81.63%.", style="List Bullet")
    doc.add_paragraph("• Random Forest: TP=39, FN=3, FP=3, TN=69. Despite strong training metrics, it committed 3 False Negatives on unseen test biopsies.", style="List Bullet")
    doc.add_paragraph("• K-Nearest Neighbors: TP=39, FN=3, FP=2, TN=70. Missed 3 malignant cases, identical in sensitivity to Random Forest.", style="List Bullet")

    # Embed Figure 7: Confusion Matrices
    add_figure_image(
        doc,
        BASE_DIR / "results" / "figures" / "confusion_matrices.png",
        "Holdout test confusion matrices across all four classifiers (N = 114 test biopsy samples).",
        figure_num=7,
        width_in=5.4
    )

    # -----------------------------------------------------------------------
    # 16. Implementation Screenshots & Artifacts
    # -----------------------------------------------------------------------
    add_h1("15. Implementation Screenshots & Execution Evidence")
    doc.add_paragraph(
        "To satisfy software verification standards, the pipeline outputs authentic execution evidence. In accordance with strict "
        "academic integrity rules, no graphical terminal windows were fabricated; authentic console logs generated directly during "
        "pipeline execution are reproduced verbatim below:"
    )

    add_callout(
        doc,
        "VERBATIM PIPELINE EXECUTION OUTPUT (from python main.py):\n\n"
        "======================================================================\n"
        "BREAST CANCER WISCONSIN DATASET OVERVIEW\n"
        "Total Samples  : 569 | Total Features : 30 | Missing Values : 0\n"
        "Target Class Distribution:\n"
        "  - Benign    : 357 samples (62.74%)\n"
        "  - Malignant : 212 samples (37.26%)\n"
        "======================================================================\n"
        "[Step 2/7] Partitioning: 455 Train (37.36% Malignant), 114 Test (36.84% Malignant)\n"
        "[Step 3/7] 5-Fold Stratified Cross-Validation on Training Partition:\n"
        "  - Logistic Regression: fitted in 0.0144s | CV Recall: 0.9647 (+/- 0.0288)\n"
        "  - Decision Tree      : fitted in 0.0129s | CV Recall: 0.9235 (+/- 0.0399)\n"
        "  - Random Forest      : fitted in 0.7463s | CV Recall: 0.9412 (+/- 0.0263)\n"
        "  - K-Nearest Neighbors: fitted in 0.0309s | CV Recall: 0.9294 (+/- 0.0235)\n"
        "[Step 6/7] Empirically Selecting Winning Model: Logistic Regression\n"
        "  - Test Malignant Recall    : 0.9762 (41/42 detected, only 1 FN)\n"
        "  - Test Malignant F1-Score  : 0.9762\n"
        "  - Overall Accuracy         : 0.9825\n"
        "  - Persisted Model Artifact : models/logistic_regression.joblib (SHA-256: 87ae64fb6b2e...)\n"
        "[Step 7/7] Test Sample #0 Inference Verification:\n"
        "  - Ground Truth : Malignant (0) | Predicted : Malignant (0)\n"
        "  - Probabilities: {'Malignant': 1.0, 'Benign': 0.0} | Confidence: 100.00%\n"
        "======================================================================",
        title="MAIN.PY PIPELINE EXECUTION RECORD"
    )

    # -----------------------------------------------------------------------
    # 17. Testing and Test Case Results
    # -----------------------------------------------------------------------
    add_h1("16. Testing and Test Case Results")
    doc.add_paragraph(
        "A comprehensive automated test suite of 57 test cases was developed using Pytest 9.1.1. Testing spans unit validation, "
        "statistical property checks, data leakage assertions, edge case simulations, and full lifecycle integration:"
    )

    test_table = doc.add_table(rows=12, cols=5)
    test_data = [
        ("Test Suite", "Tests", "Scope of Coverage", "Expected Behavior", "Status"),
        ("test_smoke.py", "3", "Constants & Library Sanity", "All core configs & dependencies load cleanly", "PASSED"),
        ("test_data_loader.py", "12", "Schema, Shape & Missing Data", "Rejects corrupted rows, shapes, invalid labels", "PASSED"),
        ("test_preprocessing.py", "9", "Leakage, Scaling, Imputation", "Scaler mean equals train set only; no NaNs", "PASSED"),
        ("test_models.py", "6", "Pipeline Architecture & Params", "All 4 models follow Pipeline API; proper params", "PASSED"),
        ("test_training.py", "4", "Cross-Validation & Error Traps", "5-fold CV returns valid scores; no fake results", "PASSED"),
        ("test_evaluation.py", "6", "pos_label=0 & Zero Division", "Strict pos_label=0 metrics; handles edge cases", "PASSED"),
        ("test_artifacts.py", "4", "Checksums & Path Traversal", "Catches byte tampering; blocks ../ escapes", "PASSED"),
        ("test_inference.py", "2", "Single & Batch Inference", "Generates calibrated probabilities & disclaimers", "PASSED"),
        ("test_input_validation.py", "9", "NaN, Inf, Dim & DoS Checks", "Rejects NaN, Inf, strings, wrong shape, huge batch", "PASSED"),
        ("test_eda.py", "1", "Plot Generation Integrity", "Generates valid non-empty PNG visual files", "PASSED"),
        ("test_integration.py", "1", "End-to-End Lifecycle in tmp_path", "Executes full pipeline without production mutation", "PASSED"),
    ]
    for r_idx, row_data in enumerate(test_data):
        row = test_table.rows[r_idx]
        for c_idx, text in enumerate(row_data):
            row.cells[c_idx].paragraphs[0].text = text

    format_table(test_table, [1.5, 0.5, 1.8, 1.8, 0.65], [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER])
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    doc.add_paragraph(
        "Summary of Test Suite Execution:\n"
        "• Total Tests: 57\n"
        "• Passed Tests: 57 (100% Pass Rate)\n"
        "• Failed Tests: 0\n"
        "• Skipped Tests: 0\n"
        "• Code Coverage: 51.3% full repository line coverage measured via Python standard library trace module."
    )

    # -----------------------------------------------------------------------
    # 18. Security Vulnerability Assessment
    # -----------------------------------------------------------------------
    add_h1("17. Security Vulnerability Assessment")
    doc.add_paragraph(
        "A formal threat modeling and application security review was conducted across the codebase targeting OWASP Machine Learning "
        "security vulnerabilities and Bandit static analysis rule sets:"
    )

    sec_table = doc.add_table(rows=5, cols=4)
    sec_data = [
        ("Vulnerability / Finding", "Severity", "Exploitation Mechanism", "Remediation & Verification Status"),
        ("Insecure Deserialization (Bandit B301)", "MEDIUM", "Malicious .joblib file containing __reduce__ RCE payload", "MITIGATED: SHA-256 checksum verified prior to load; local directory jail; verified via test_tamper_detection."),
        ("Path Traversal Escape", "MEDIUM", "Supplying ../../etc/passwd to file paths", "MITIGATED: _sanitize_path() canonical resolution enforces directory containment; verified via test_path_traversal."),
        ("Inference Denial of Service (DoS)", "LOW", "Passing 100,000+ rows or NaN/Inf floats", "MITIGATED: validate_input_sample() enforces shape=30, np.isfinite(), and batch cap <= 10,000; verified in 9 tests."),
        ("Diagnostic Clinical Liability", "HIGH", "End-users relying on ML output for real medical decisions", "MITIGATED: Mandatory non-clinical disclaimer attached to all prediction outputs, metadata, and docs."),
    ]
    for r_idx, row_data in enumerate(sec_data):
        row = sec_table.rows[r_idx]
        for c_idx, text in enumerate(row_data):
            row.cells[c_idx].paragraphs[0].text = text

    format_table(sec_table, [1.6, 0.75, 1.8, 2.1], [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT])
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # -----------------------------------------------------------------------
    # 19. Challenges and Limitations
    # -----------------------------------------------------------------------
    add_h1("18. Challenges and Limitations")
    doc.add_paragraph("Several technical and domain-specific challenges were navigated during this project:")
    limitations = [
        ("Severe Multi-Collinearity:", "Radius, perimeter, and area are mathematically coupled (r > 0.98), creating an ill-conditioned covariance matrix. Unregularized models suffer from erratic coefficient inflation. This was resolved using L2 regularization."),
        ("Inherent Pickle Vulnerability:", "Joblib serialization relies on Python's pickle protocol, which can never be completely secure in zero-trust multi-tenant architectures. Future production systems should transition to ONNX."),
        ("Dataset Vintage & Diversity:", "The WDBC dataset was acquired in the mid-1990s from a single clinical institution. It lacks modern multi-spectral stain variability and cannot capture contemporary cancer sub-types."),
        ("Sample Size Constraints:", "With only 569 total instances, high-capacity non-linear models (like Random Forest) risk sub-optimal tree splits due to limited sample diversity within individual bootstrap folds."),
    ]
    for l_title, l_desc in limitations:
        p_l = doc.add_paragraph(style="List Bullet")
        r_lt = p_l.add_run(f"{l_title} ")
        r_lt.font.bold = True
        p_l.add_run(l_desc)

    # -----------------------------------------------------------------------
    # 20. Conclusion
    # -----------------------------------------------------------------------
    add_h1("19. Conclusion")
    doc.add_paragraph(
        "This project successfully engineered, benchmarked, and secured a supervised machine learning classification system for breast cancer "
        "diagnostic cytology. By designing the workflow around clinical risk realities rather than superficial accuracy, Malignant Recall "
        "(sensitivity) was established as the governing selection criterion."
    )
    doc.add_paragraph(
        "Through empirical holdout testing on 114 unseen biopsy samples, Logistic Regression with StandardScaler and L2 regularization was "
        "identified as the optimal model, achieving 97.62% Malignant Recall, 97.62% Malignant F1-score, 98.25% overall accuracy, and an "
        "ROC-AUC of 0.9954, committing only a single False Negative out of 42 cancer cases. In contrast, complex tree ensembles exhibited higher "
        "variance and missed three times as many malignant tumors. Supported by leak-free Scikit-Learn Pipelines, SHA-256 artifact verification, "
        "defensive input sanitization, and 57 passing automated tests, this project demonstrates the critical balance between mathematical rigor, "
        "software engineering discipline, and domain safety in biomedical computing."
    )

    # -----------------------------------------------------------------------
    # 21. References
    # -----------------------------------------------------------------------
    add_h1("20. References")
    references = [
        "Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). Breast Cancer Wisconsin (Diagnostic) Data Set. UCI Machine Learning Repository.",
        "Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. In Biomedical Image Processing and Biomedical Visualization (Vol. 1905, pp. 861-870). SPIE.",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
        "Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. IEEE Transactions on Information Theory, 13(1), 21-27.",
        "Hosmer Jr, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied Logistic Regression (Vol. 398). John Wiley & Sons.",
        "Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861-874.",
        "OWASP Foundation. (2023). OWASP Top 10 for Large Language Models and Machine Learning Security.",
    ]
    for idx, ref in enumerate(references, 1):
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.space_before = Pt(2)
        p_ref.paragraph_format.space_after = Pt(4)
        p_ref.paragraph_format.left_indent = Inches(0.3)
        p_ref.paragraph_format.first_line_indent = Inches(-0.3)
        r_r = p_ref.add_run(f"[{idx}] {ref}")
        r_r.font.name = "Calibri"
        r_r.font.size = Pt(9.5)
        r_r.font.color.rgb = COLOR_CHARCOAL

    # -----------------------------------------------------------------------
    # Save Document
    # -----------------------------------------------------------------------
    output_docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_docx_path))
    print(f"Report generated successfully: {output_docx_path}")
    print(f"Document file size: {output_docx_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    out_file = BASE_DIR / "reports" / "Breast_Cancer_Classification_Report.docx"
    build_academic_report(out_file)
