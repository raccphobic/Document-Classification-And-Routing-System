"""Text cleaning shared by training and inference.

Same steps as notebooks/preprocessing.ipynb (the `text_clean` column), so the model
sees the same input at training time and in the API.
"""
import html
import re
import unicodedata


def clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    s = html.unescape(text)
    s = re.sub(r"<[^>]+>", " ", s)                # HTML tags
    s = re.sub(r"(https?://|www\.)\S+", " ", s)    # URLs
    s = re.sub(r"#{2,}", " ", s)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[\x00-\x1f\x7f]", " ", s)         # control characters
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\d+", "0", s.lower())
