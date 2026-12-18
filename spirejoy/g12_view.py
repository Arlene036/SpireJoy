"""Offline inspection over known legal options. All selectors are diagnostic."""

from g7_view import page
from g12_collect import OUT

if __name__ == "__main__":
    page(OUT, "knowledge/compare12.html", extra=True)
