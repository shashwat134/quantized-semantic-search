from pptx import Presentation
from Ingestion.utils.text_utils import clean_text


class PptxExtractor:
    """Extract text from PPTX files using python-pptx."""

    def extract(self, file_path: str) -> list[dict]:
        """
        Extract text slide-by-slide from a PPTX file.
        """
        results = []
        prs = Presentation(file_path)

        for slide_num, slide in enumerate(prs.slides, start=1):
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        text = clean_text(paragraph.text)
                        if text:
                            texts.append(text)

                # Extract text from tables in slides
                if shape.has_table:
                    for row in shape.table.rows:
                        row_text = " | ".join(
                            clean_text(cell.text) for cell in row.cells if cell.text.strip()
                        )
                        if row_text:
                            texts.append(row_text)

            if texts:
                results.append({
                    "text": "\n".join(texts),
                    "metadata": {
                        "slide": slide_num,
                        "total_slides": len(prs.slides),
                    }
                })

        return results
