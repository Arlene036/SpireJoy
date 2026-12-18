"""Render the Graph 9 menu comparison from frozen raw logits."""

from g7_view import page
from g9_collect import OUT

if __name__ == "__main__":
    page(OUT, "knowledge/compare9.html", extra=False)
