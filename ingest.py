import os
import re
from pathlib import Path
import pymupdf  # PyMuPDF

# ---------------------------------------------------------
# 1. Configure your paths
# ---------------------------------------------------------
PDF_PATH = Path(r"C:\Users\R.VENKAT\Desktop\Python codes\Global_Invest_Telangana\Invest_Telangana_Global_Summit.pdf")
OUTPUT_DIR = Path(r"C:\Users\R.VENKAT\Desktop\Python codes\Global_Invest_Telangana")
OUTPUT_MD_PATH = OUTPUT_DIR / "Invest_Telangana_Global_Summit.md"


def clean_text(text: str) -> str:
    """Clean excessive whitespace and weird line breaks from PDF extraction."""
    # Replace multiple spaces/tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into 2 (keeps paragraph breaks intact)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_to_markdown(pdf_path: Path, output_md_path: Path) -> None:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    output_md_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Opening PDF: {pdf_path}")
    doc = pymupdf.open(pdf_path)

    md_sections = [
        f"# Global Invest Telangana 2026\n",
        f"*Source file: {pdf_path.name} | Total pages: {len(doc)}*\n",
        "---\n",
    ]

    for page_num, page in enumerate(doc, start=1):
        # Extract text sorted in natural reading order
        raw_text = page.get_text("text", sort=True)
        cleaned = clean_text(raw_text)

        if not cleaned:
            continue

        # Add a clear Markdown heading per page for easier RAG chunking & citations
        md_sections.append(f"## Page {page_num}\n\n{cleaned}\n\n---\n")

    doc.close()

    full_markdown = "\n".join(md_sections)
    output_md_path.write_text(full_markdown, encoding="utf-8")

    print(f"Conversion complete!")
    print(f"Saved Markdown to: {output_md_path.resolve()}")
    print(f"Total characters written: {len(full_markdown):,}")


if __name__ == "__main__":
    pdf_to_markdown(PDF_PATH, OUTPUT_MD_PATH)