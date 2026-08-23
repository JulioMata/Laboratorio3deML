"""Carga de documentos PDF para el flujo de recuperación y QA."""

from pathlib import Path

from pypdf import PdfReader

from src.chunking import crear_chunks


def extraer_pdf(pdf_path):
    """Devuelve el texto por página y el número total de páginas del PDF."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el PDF: {path}")

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return pages, len(reader.pages)


def cargar_pdf_como_chunks(pdf_path, chunk_size=300, overlap=50):
    """Extrae un PDF y conserva la página de origen en cada fragmento."""
    pages, page_count = extraer_pdf(pdf_path)
    chunks = []
    metadata = []
    for page_number, page_text in enumerate(pages, start=1):
        for chunk in crear_chunks(page_text, chunk_size=chunk_size, overlap=overlap):
            chunks.append(chunk)
            metadata.append({"pagina": page_number})

    if not chunks:
        raise ValueError("El PDF no contiene texto extraíble")
    return chunks, metadata, page_count