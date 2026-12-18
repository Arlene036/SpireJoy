"""Render the Graph 10 menu comparison from frozen raw logits."""

from g7_view import page
from g10_run import OUT

if __name__ == "__main__":
    page(OUT, "knowledge/compare10.html", extra=False)
