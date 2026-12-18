"""Compare raw scores on the same 941 draft menus. No game or telemetry access."""

from g7_view import page
from g11_run import OUT

if __name__ == "__main__":
    page(OUT, "knowledge/compare11.html", extra=False)
