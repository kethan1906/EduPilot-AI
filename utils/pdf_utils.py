from exceptions import DocumentError


def extract_pdf_pages(file):
    """Read an uploaded PDF from memory; return [{"page": n, "text": str}, ...].

    Pages without extractable text (e.g. scanned images) are skipped.
    """
    try:
        import pymupdf  # PyMuPDF >= 1.24.3 (the old "fitz" name is deprecated)
    except ImportError:  # pragma: no cover - older PyMuPDF
        import fitz as pymupdf

    data = file.read()
    if not data:
        raise DocumentError("The uploaded file is empty.")
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentError("Could not read the PDF. The file may be corrupt.") from exc

    try:
        if pdf.needs_pass:
            raise DocumentError("The PDF is password-protected and cannot be read.")
        pages = []
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            if text.strip():
                pages.append({"page": page_number, "text": text})
        return pages
    finally:
        pdf.close()
