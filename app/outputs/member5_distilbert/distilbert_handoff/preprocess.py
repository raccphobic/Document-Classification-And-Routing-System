"""Text cleaning shared with Member 1's preprocessing notebook.

Only function definitions here: importing this file reads no datasets and writes no files.
"""
import html
import re
import unicodedata


def strip_noise(s: str) -> str:
    s = html.unescape(s)                                # "&amp;" -> "&"
    s = re.sub(r"<[^>]+>", " ", s)                      # HTML tags
    s = re.sub(r"(https?://|www\.)\S+", " ", s)         # URLs
    s = re.sub(r"#{2,}", " ", s)                        # runs like ###
    s = unicodedata.normalize("NFKC", s)                # odd unicode -> standard
    s = re.sub(r"[\x00-\x1f\x7f]", " ", s)              # control characters
    return re.sub(r"\s+", " ", s).strip()               # collapse whitespace


def to_text_light(text) -> str:
    """Cleaned text with the ORIGINAL casing kept (what DistilBERT was trained on)."""
    return strip_noise(text if isinstance(text, str) else "")


def preprocess(text) -> dict:
    light = to_text_light(text)
    norm = light.lower()
    return {"text_light": light, "text_norm": norm, "text_clean": re.sub(r"\d+", "0", norm)}