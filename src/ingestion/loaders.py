from pathlib import Path

import fitz  # PyMuPDF
from bs4 import BeautifulSoup
from pypdf import PdfReader


def load_md(path: str | Path) -> str:
    path = Path(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def load_html(path: str | Path) -> str:
    path = Path(path)
    html = path.read_text(encoding="utf-8", errors="ignore")

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            lines.append(line)

    return "\n".join(lines)


def load_pdf_with_pypdf(path: Path) -> str:
    reader = PdfReader(str(path), strict=False)

    pages = []

    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            print(f"[WARNING] pypdf failed on page {i} from {path.name}: {e}")
            text = ""

        text = text.strip()

        if text:
            pages.append(f"\n[PAGE {i}]\n{text}")

    return "\n".join(pages)


def load_pdf_with_pymupdf(path: Path) -> str:
    pages = []

    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            try:
                text = page.get_text("text") or ""
            except Exception as e:
                print(f"[WARNING] PyMuPDF failed on page {i} from {path.name}: {e}")
                text = ""

            text = text.strip()

            if text:
                pages.append(f"\n[PAGE {i}]\n{text}")

    return "\n".join(pages)


def load_pdf(path: str | Path) -> str:
    path = Path(path)

    text = load_pdf_with_pypdf(path)

    if len(text.strip()) < 500:
        print(f"[INFO] Falling back to PyMuPDF for {path.name}")
        text = load_pdf_with_pymupdf(path)

    return text