from pathlib import Path

import pdfplumber
from docx import Document

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt")


class DocumentLoadError(ValueError):
    """The file could not be read or contained no usable text."""


def load_document(file_path: str) -> str:
    """Extract text from PDF, DOCX, or TXT."""
    suffix = Path(file_path).suffix.lower()

    try:
        if suffix == ".pdf":
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text

        if suffix == ".docx":
            doc = Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs])

        if suffix == ".txt":
            raw = Path(file_path).read_bytes()
            for encoding in ("utf-8-sig", "cp1252"):
                try:
                    return raw.decode(encoding)
                except UnicodeDecodeError:
                    continue
            return raw.decode("latin-1")

    except Exception as error:
        raise DocumentLoadError(
            f"Could not read the {suffix.lstrip('.').upper()} file; it may be corrupted or password-protected."
        ) from error

    raise DocumentLoadError(
        f"Unsupported file type '{suffix or 'none'}'. Use {', '.join(SUPPORTED_EXTENSIONS)}."
    )
