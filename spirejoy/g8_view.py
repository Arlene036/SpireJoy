"""Render the Graph 8 menu comparison from frozen raw logits."""

from g7_view import page
from g8_collect import OUT

if __name__ == "__main__":
    page(OUT, "knowledge/compare8.html", extra=False)
