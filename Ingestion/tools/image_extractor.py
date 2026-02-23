from Ingestion.utils.text_utils import clean_text

try:
    import easyocr
    _EASYOCR_AVAILABLE = True
except ImportError:
    _EASYOCR_AVAILABLE = False

try:
    import pytesseract
    from PIL import Image
    _TESSERACT_AVAILABLE = True
except ImportError:
    _TESSERACT_AVAILABLE = False


class ImageExtractor:
    """Extract text from images using OCR (EasyOCR or Tesseract)."""

    def __init__(self):
        self._reader = None
        if _EASYOCR_AVAILABLE:
            self._reader = easyocr.Reader(["en"], gpu=False)

    def extract(self, file_path: str) -> list[dict]:
        """
        Extract text from an image file using OCR.
        Prefers EasyOCR, falls back to Tesseract.
        """
        text = ""

        if _EASYOCR_AVAILABLE and self._reader:
            results = self._reader.readtext(file_path, detail=0)
            text = " ".join(results)
        elif _TESSERACT_AVAILABLE:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
        else:
            raise RuntimeError(
                "No OCR library available. Install easyocr or pytesseract."
            )

        text = clean_text(text)

        if text:
            return [{
                "text": text,
                "metadata": {"source": "ocr"}
            }]
        return []
