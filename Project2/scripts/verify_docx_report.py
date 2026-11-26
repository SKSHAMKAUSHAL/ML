"""Verification script for the generated Word document report."""

import sys
from pathlib import Path
import docx

BASE_DIR = Path(__file__).resolve().parent.parent
DOCX_PATH = BASE_DIR / "reports" / "Breast_Cancer_Classification_Report.docx"

def verify_report():
    print("=" * 70)
    print("VERIFYING GENERATED WORD REPORT INTEGRITY")
    print("=" * 70)

    if not DOCX_PATH.exists():
        print(f"FAILED: Report file not found at {DOCX_PATH}")
        return 1

    print(f"File exists: {DOCX_PATH}")
    print(f"File size  : {DOCX_PATH.stat().st_size:,} bytes")

    doc = docx.Document(str(DOCX_PATH))
    print(f"Total Paragraphs: {len(doc.paragraphs)}")
    print(f"Total Tables    : {len(doc.tables)}")

    # Check images / inline shapes
    inline_shapes_count = 0
    for p in doc.paragraphs:
        for r in p.runs:
            # Check for embedded drawing elements
            if r._r.xpath(".//a:blip"):
                inline_shapes_count += len(r._r.xpath(".//a:blip"))

    print(f"Embedded Images (blip elements): {inline_shapes_count}")

    # Collect text from both body paragraphs and table cells
    body_text = [p.text for p in doc.paragraphs]
    table_text = [cell.text for table in doc.tables for row in table.rows for cell in row.cells]
    full_text = "\n".join(body_text + table_text)
    expected_sections = [
        "Breast Cancer Classification",
        "1. Abstract",
        "2. Introduction",
        "3. Problem Statement",
        "4. Project Objectives",
        "5. Dataset Description",
        "6. Technologies Used",
        "7. System Architecture",
        "8. Methodology",
        "9. Data Preprocessing",
        "10. Machine Learning Algorithms",
        "11. Model Training",
        "12. Model Evaluation Metrics",
        "13. Results and Model Comparison",
        "14. Confusion Matrix Analysis",
        "15. Implementation Screenshots & Execution Evidence",
        "16. Testing and Test Case Results",
        "17. Security Vulnerability Assessment",
        "18. Challenges and Limitations",
        "19. Conclusion",
        "20. References",
    ]

    missing_sections = [s for s in expected_sections if s not in full_text]
    if missing_sections:
        print(f"FAILED: Missing sections: {missing_sections}")
        return 1
    else:
        print("✓ All 21 required academic sections verified present!")

    # Verify key empirical values
    key_terms = ["0.9762", "0.9825", "0.9954", "Logistic Regression", "57", "SHA-256", "pos_label=0"]
    missing_terms = [t for t in key_terms if t not in full_text]
    if missing_terms:
        print(f"FAILED: Missing key terms: {missing_terms}")
        return 1
    else:
        print("✓ All critical empirical metrics and terms verified in text!")

    print("=" * 70)
    print("REPORT QUALITY & INTEGRITY VERIFICATION: PASSED (100%)")
    print("=" * 70)
    return 0

if __name__ == "__main__":
    sys.exit(verify_report())
