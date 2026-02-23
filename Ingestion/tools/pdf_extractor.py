import fitz  # PyMuPDF
from Ingestion.utils.text_utils import clean_text


class PDFExtractor:
    """Extract text from PDF files using PyMuPDF."""

    def extract(self, file_path: str) -> list[dict]:
        """
        Extract text page-by-page from a PDF.

        Returns:
            list of {text, metadata} dicts, one per page.
        """
        results = []
        doc = fitz.open(file_path)

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            text = clean_text(text)

            if text:
                results.append({
                    "text": text,
                    "metadata": {
                        "page": page_num + 1,
                        "total_pages": len(doc),
                    }
                })

        doc.close()
        return results
