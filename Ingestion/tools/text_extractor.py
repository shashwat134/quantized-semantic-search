import os
import json
import csv
from Ingestion.utils.text_utils import clean_text, strip_html


class TextExtractor:
    """Extract text from plain text, CSV, JSON, Markdown, and HTML files."""

    def extract(self, file_path: str) -> list[dict]:
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".csv":
            return self._extract_csv(file_path)
        elif ext == ".json":
            return self._extract_json(file_path)
        elif ext in (".html", ".htm"):
            return self._extract_html(file_path)
        else:
            return self._extract_plain(file_path)

    def _extract_plain(self, file_path: str) -> list[dict]:
        """Read .txt, .md, or any plain text file."""
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        text = clean_text(text)
        if text:
            return [{"text": text, "metadata": {"format": "plain_text"}}]
        return []

    def _extract_csv(self, file_path: str) -> list[dict]:
        """Read CSV and join rows as pipe-separated text."""
        rows_text = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                cleaned = [clean_text(cell) for cell in row if cell.strip()]
                if cleaned:
                    rows_text.append(" | ".join(cleaned))

        if rows_text:
            return [{
                "text": "\n".join(rows_text),
                "metadata": {"format": "csv", "row_count": len(rows_text)}
            }]
        return []

    def _extract_json(self, file_path: str) -> list[dict]:
        """Read JSON and convert to readable text."""
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)

        if isinstance(data, list):
            text = "\n".join(json.dumps(item, indent=2) for item in data[:100])
        else:
            text = json.dumps(data, indent=2)

        text = clean_text(text)
        if text:
            return [{"text": text, "metadata": {"format": "json"}}]
        return []

    def _extract_html(self, file_path: str) -> list[dict]:
        """Read HTML and strip tags."""
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()

        text = strip_html(html)
        text = clean_text(text)
        if text:
            return [{"text": text, "metadata": {"format": "html"}}]
        return []
