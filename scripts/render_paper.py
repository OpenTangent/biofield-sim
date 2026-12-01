"""Build the review HTML and PDF with proper metadata. Requires pandoc, Playwright, Chromium, and optionally Ghostscript (gs).

Usage: python3 scripts/render_paper.py [--chromium /path/to/chromium]
No publication, upload or repository commit is performed.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
from playwright.sync_api import sync_playwright

PAPER_TITLE = (
    "Morphological Memory: Evaluating Basal-Cognition Priors, Convergent Graph Diffusion, "
    "and Epistemic Turn-0 Priming in Long-Horizon Synthetic Agents"
)
PAPER_AUTHOR = "Andrew Craucamp"
PAPER_SUBJECT = (
    "Basal cognition falsification, convergent Personalized PageRank readout, "
    "LongMemEval n=186 confirmatory ablation, and Wipe-20 2x2 factorial evaluation"
)
PAPER_KEYWORDS = (
    "Agent Memory, Basal Cognition, Morphological Memory, Personalized PageRank, "
    "Label Propagation, Hybrid Retrieval, LongMemEval, Wipe Resumption, 2x2 Factorial Ablation"
)


def _ps_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def stamp_pdf_metadata(pdf_path: Path) -> None:
    """Stamp PDF Info dictionary Title/Author/Subject/Keywords cleanly via Ghostscript without downsampling."""
    gs = shutil.which("gs")
    if not gs:
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        mark = tmp / "pdfmark.ps"
        mark.write_text(
            f"[ /Title ({_ps_escape(PAPER_TITLE)})\n"
            f"  /Author ({_ps_escape(PAPER_AUTHOR)})\n"
            f"  /Subject ({_ps_escape(PAPER_SUBJECT)})\n"
            f"  /Keywords ({_ps_escape(PAPER_KEYWORDS)})\n"
            "  /DOCINFO pdfmark\n",
            encoding="utf-8",
        )
        out_tmp = tmp / "stamped.pdf"
        subprocess.run(
            [
                gs,
                "-q",
                "-dNOPAUSE",
                "-dBATCH",
                "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.6",
                "-dEmbedAllFonts=true",
                "-dCompressFonts=true",
                "-dDownsampleColorImages=false",
                "-dDownsampleGrayImages=false",
                "-dDownsampleMonoImages=false",
                f"-sOutputFile={out_tmp}",
                str(pdf_path),
                str(mark),
            ],
            check=True,
        )
        shutil.move(str(out_tmp), str(pdf_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", default=None)
    args = parser.parse_args()
    paper = Path(__file__).resolve().parents[1] / "paper"
    html_path = paper / "manuscript.html"
    pdf_path = paper / "manuscript.pdf"

    # Use pagetitle (sets HTML <title> cleanly without duplicating the Markdown H1/author header)
    subprocess.run(
        [
            "pandoc",
            "manuscript.md",
            "-s",
            "--mathjax",
            "--css=academic.css",
            f"--metadata=pagetitle:{PAPER_TITLE}",
            "-o",
            "manuscript.html",
        ],
        cwd=paper,
        check=True,
    )

    # Inject clean <meta name="author"> and <meta name="description"> into HTML <head>
    html_text = html_path.read_text(encoding="utf-8")
    meta_block = (
        f'  <meta name="author" content="{PAPER_AUTHOR}" />\n'
        f'  <meta name="description" content="{PAPER_SUBJECT}" />\n'
        f'  <meta name="keywords" content="{PAPER_KEYWORDS}" />\n'
    )
    if '<meta name="author"' not in html_text:
        html_text = html_text.replace("</head>", f"{meta_block}</head>", 1)
        html_path.write_text(html_text, encoding="utf-8")

    executable = args.chromium or shutil.which("chromium") or shutil.which("chromium-browser")
    with sync_playwright() as playwright:
        options = {"headless": True}
        if executable:
            options["executable_path"] = executable
        browser = playwright.chromium.launch(**options)
        try:
            page = browser.new_page()
            page.goto(html_path.as_uri(), wait_until="networkidle", timeout=60000)
            page.wait_for_function("window.MathJax && MathJax.startup && MathJax.startup.promise", timeout=60000)
            page.evaluate("async () => { await MathJax.startup.promise; await document.fonts.ready; }")
            errors = page.locator("mjx-merror").count()
            if errors:
                raise RuntimeError(f"MathJax reported {errors} rendering errors")
            if not page.evaluate("Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)"):
                raise RuntimeError("An image failed to load")
            page.pdf(
                path=str(pdf_path),
                prefer_css_page_size=True,
                print_background=True,
                display_header_footer=False,
            )
        finally:
            browser.close()

    stamp_pdf_metadata(pdf_path)
    print(f"Rendered {pdf_path}")


if __name__ == "__main__":
    main()
