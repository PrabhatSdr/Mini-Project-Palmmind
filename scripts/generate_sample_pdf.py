"""Generate ``sample_documents/company_benefits.pdf`` (a multi-page sample PDF).

Usage::

    python scripts/generate_sample_pdf.py
"""

from pathlib import Path

import pymupdf

PAGES: list[tuple[str, str]] = [
    (
        "Palm Horizon Technologies - Benefits Guide (Sample)",
        "This fictional guide describes employee benefits. It is used to demonstrate "
        "page-level citations in the document question-answering system.\n\n"
        "Health Insurance. All permanent employees are covered by group health insurance "
        "from their first day. The policy covers the employee, their spouse and up to two "
        "children. The annual coverage limit is NPR 500,000 per family. Outpatient "
        "consultations are reimbursed up to NPR 25,000 per year.",
    ),
    (
        "Retirement and Savings",
        "The company contributes 10 percent of basic salary to the Provident Fund, matched "
        "by a 10 percent employee contribution. Gratuity is paid after five years of "
        "continuous service at the rate of one month of basic salary per year of service.\n\n"
        "Employees may also join the voluntary savings scheme, which deducts a fixed amount "
        "from each salary and pays 6 percent annual interest.",
    ),
    (
        "Equipment and Travel",
        "Every employee receives a laptop on joining. Laptops are replaced every three years. "
        "Employees working remotely may claim an internet allowance of NPR 2,000 per month.\n\n"
        "Business travel must be approved in advance by a line manager. Domestic travel is "
        "reimbursed at actual cost with a daily meal allowance of NPR 1,500. International "
        "travel requires approval from a director.",
    ),
]


def build_pdf(output: Path) -> None:
    """Write a PDF with one titled section per page."""
    document = pymupdf.open()
    for title, body in PAGES:
        page = document.new_page()
        page.insert_text((56, 72), title, fontsize=16, fontname="helv")
        page.insert_textbox(pymupdf.Rect(56, 100, 540, 800), body, fontsize=11, fontname="helv")
    document.set_metadata(
        {"title": "Benefits Guide (Sample)", "author": "Palm Horizon (fictional)"}
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    document.close()


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "sample_documents" / "company_benefits.pdf"
    build_pdf(target)
    print(f"Wrote {target}")
