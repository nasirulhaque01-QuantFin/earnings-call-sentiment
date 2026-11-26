"""Stage 10 -- render the report to a print-ready PDF.

The HTML report is authored for the browser (and for publishing as an
Artifact), so it ships without a document wrapper and with a light/dark token
system. Printing needs neither: this stage wraps the same body in a standalone
document, pins it to the light palette, and adds a print stylesheet that
controls page geometry and, more importantly, stops figures and tables being
sliced across a page break.

Rendering goes through headless Chrome (or Edge) because it is the same engine
the HTML was designed against -- so the PDF is the report, not an approximation
of it.

Run:  python scripts/10_pdf.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import path_for  # noqa: E402
from ecsa.utils import get_logger, timed  # noqa: E402

logger = get_logger("ecsa.pdf")

# Chromium-family browsers, in preference order.
BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


def find_browser() -> str | None:
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        p = shutil.which(name)
        if p:
            return p
    for cand in BROWSER_CANDIDATES:
        if Path(cand).exists():
            return cand
    return None


# Print-specific overrides, appended after the report's own stylesheet.
PRINT_CSS = """
/* --- Print geometry ------------------------------------------------------ */
@page{ size:A4; margin:17mm 15mm 19mm; }
@page:first{ margin-top:20mm; }

html,body{ background:#fff !important; }
body{ font-size:10.4pt; line-height:1.55; }
.wrap{ max-width:none; margin:0; padding:0; }

/* Keep indivisible blocks whole. A CAR table split across a page break, or a
   figure orphaned from its caption, is the main way an otherwise fine HTML
   report degrades into an unreadable PDF. */
figure, .tblwrap, .callout, .abstract{ break-inside:avoid; page-break-inside:avoid; }
figure figcaption{ break-before:avoid; }
h1,h2,h3{ break-after:avoid; page-break-after:avoid; }
h2{ break-before:auto; margin-top:1.9em; }
p, li{ orphans:3; widows:3; }
table.tbl{ font-size:7.6pt; }
table.tbl th{ position:static; }          /* sticky headers are meaningless in print */
table.tbl th, table.tbl td{ padding:4px 7px; }
.tblwrap{ overflow:visible; }             /* let wide tables shrink rather than clip */

figure img{ max-height:158mm; width:auto; max-width:100%; margin:0 auto; }

h1{ font-size:20pt; }
h2{ font-size:13.5pt; }
h3{ font-size:11pt; }
.meta{ font-size:7.4pt; }
.abstract p{ font-size:9.8pt; }
figcaption, .caption, .foot{ font-size:8.2pt; }

a{ color:#0072B2; text-decoration:none; }
/* Footnote the destination of external links, which a printed page cannot follow. */
.foot a[href^="http"]::after{ content:" (" attr(href) ")"; font-size:.85em; color:#5A6672; }
"""


def build_print_html(src: Path, dest: Path) -> Path:
    """Wrap the report body in a standalone, light-pinned print document."""
    raw = src.read_text(encoding="utf-8")
    # `data-theme="light"` pins the palette: the report's dark tokens live
    # behind `:root:not([data-theme="light"])`, so this deterministically
    # selects the light set regardless of the rendering machine's OS setting.
    doc = (
        '<!DOCTYPE html>\n<html lang="en" data-theme="light">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"{raw}\n"
        f"<style>{PRINT_CSS}</style>\n"
        "</head>\n<body>\n</body>\n</html>\n"
    )
    # The report emits <title>, <link>, <style> then body markup. Browsers hoist
    # head-only elements and reparent the rest into <body>, so this renders
    # correctly; being explicit about the wrapper is what makes it printable.
    dest.write_text(doc, encoding="utf-8")
    return dest


def render_pdf(browser: str, html: Path, pdf: Path, timeout: int = 300) -> None:
    with tempfile.TemporaryDirectory() as profile:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            f"--user-data-dir={profile}",
            "--run-all-compositor-stages-before-draw",
            # Give webfonts and the base64 images time to settle before capture.
            "--virtual-time-budget=20000",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={pdf}",
            html.resolve().as_uri(),
        ]
        logger.info("rendering via %s", Path(browser).name)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if not pdf.exists():
            raise RuntimeError(
                f"headless render produced no file.\nstdout: {r.stdout[-800:]}\n"
                f"stderr: {r.stderr[-800:]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--browser", default=None, help="Path to a Chromium-family browser.")
    args = ap.parse_args(argv)

    src = path_for("outputs") / "report.html"
    if not src.exists():
        logger.error("%s not found -- run stage 9 first", src)
        return 1

    browser = args.browser or find_browser()
    if not browser:
        logger.error("No Chromium-family browser found. Install Chrome or Edge, or "
                     "pass --browser /path/to/chrome.")
        return 1

    with timed("stage 10: PDF", logger):
        print_html = build_print_html(src, path_for("outputs") / "report_print.html")
        pdf = path_for("outputs") / "Earnings_Call_Sentiment_Report.pdf"
        if pdf.exists():
            pdf.unlink()
        render_pdf(browser, print_html, pdf)

    size = pdf.stat().st_size
    logger.info("wrote %s (%.2f MB)", pdf, size / 1e6)
    try:
        import pypdf

        n = len(pypdf.PdfReader(str(pdf)).pages)
        logger.info("%d pages", n)
    except Exception:  # pragma: no cover - pypdf is optional here
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
