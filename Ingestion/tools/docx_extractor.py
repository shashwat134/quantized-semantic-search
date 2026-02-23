from docx import Document as DocxDocument
from Ingestion.utils.text_utils import clean_text


class DocxExtractor:
    """Extract text from DOCX files using python-docx."""

    def extract(self, file_path: str) -> list[dict]:
        """
        Extract text from a DOCX file.
        Returns one entry per paragraph group (joins short paragraphs).
        """
        doc = DocxDocument(file_path)
        full_text = []

        for para in doc.paragraphs:
            text = clean_text(para.text)
            if text:
                full_text.append(text)

        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(clean_text(cell.text) for cell in row.cells if cell.text.strip())
                if row_text:
                    full_text.append(row_text)

        combined = "\n".join(full_text)

        if combined:
            return [{
                "text": combined,
                "metadata": {
                    "paragraph_count": len(doc.paragraphs),
                    "table_count": len(doc.tables),
                }
            }]
        return []
