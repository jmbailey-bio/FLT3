#!/usr/bin/env python3
"""Compile FLT3_Translational_Pharmacology_Preprint.md into a publication-grade
US Letter PDF (FLT3_Translational_Pharmacology_Preprint.pdf) via Headless Chrome.

Fully portable: uses base64-embedded PNG images (zero file:// or local user URIs),
strict CSS print hygiene (hyphens: none on code, white-space: nowrap on td em / CIs),
and clean Headless Chrome flags with exit code 0 verification.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "FLT3_Translational_Pharmacology_Preprint.md"
PDF_PATH = BASE_DIR / "FLT3_Translational_Pharmacology_Preprint.pdf"
HTML_CACHE = BASE_DIR / ".cache" / "manuscript_build.html"
HTML_CACHE.parent.mkdir(parents=True, exist_ok=True)

PRINT_CSS = """
@page {
  size: letter;
  margin: 0.56in 0.55in 0.62in 0.55in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.5pt;
    color: #475569;
  }
}
* { box-sizing: border-box; }
body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 8.95pt;
  line-height: 1.36;
  color: #111827;
  margin: 0;
  padding: 0;
}
h1 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 16.0pt;
  line-height: 1.24;
  color: #0F172A;
  margin: 0 0 10px 0;
  border-bottom: 2px solid #1E3A5F;
  padding-bottom: 8px;
}
h2 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 12.0pt;
  color: #1E3A5F;
  margin: 16px 0 6px 0;
  border-bottom: 1px solid #CBD5E1;
  padding-bottom: 3px;
  page-break-after: avoid;
}
h3 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 10.3pt;
  color: #0F172A;
  margin: 12px 0 4px 0;
  page-break-after: avoid;
}
p { margin: 0 0 7px 0; text-align: justify; }
ul, ol { margin: 4px 0 8px 0; padding-left: 20px; }
li { margin-bottom: 4px; text-align: justify; }
hr { border: none; border-top: 1px solid #CBD5E1; margin: 10px 0; }
a { color: #1D4ED8; text-decoration: none; }
code, pre {
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
  font-size: 8.2pt;
  background: #F1F5F9;
  padding: 0.5px 3px;
  border-radius: 2px;
  hyphens: none;
  -webkit-hyphens: none;
  word-break: break-word;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 7.5pt;
  line-height: 1.30;
  margin: 7px 0 11px 0;
  page-break-inside: auto;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th, td {
  border: 1px solid #CBD5E1;
  padding: 3.5px 4.5px;
  vertical-align: top;
}
th {
  background: #1E3A5F;
  color: #FFFFFF;
  font-weight: 600;
  text-align: left;
}
th code {
  background: rgba(255, 255, 255, 0.18);
  color: #FFFFFF;
}
td code {
  white-space: nowrap;
}
tbody tr:nth-child(even) { background: #F8FAFC; }
td em, .nowrap {
  white-space: nowrap;
  font-style: normal;
}
img {
  width: 100%;
  max-width: 100%;
  height: auto;
  display: block;
}
.table-title {
  page-break-after: avoid;
  break-after: avoid;
  margin: 10px 0 3px 0;
}
.fig-block {
  page-break-inside: avoid;
  break-inside: avoid;
  margin: 7px 0 9px 0;
  text-align: center;
}
.fig-block img {
  width: 100%;
  max-width: 100%;
  max-height: 6.30in;
  height: auto;
  object-fit: contain;
  display: block;
  margin: 0 auto 4px auto;
}
.fig-block.fig-tall img {
  max-height: 8.45in;
}
.fig-caption {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.1pt;
  line-height: 1.35;
  color: #334155;
  text-align: left;
  margin: 0;
}
.refs ol {
  font-size: 8.0pt;
  line-height: 1.35;
  padding-left: 22px;
}
.refs li { margin-bottom: 2.5px; }
"""


def find_chrome() -> str:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError("Headless Chrome / Chromium binary not found.")


def embed_images_as_base64(html: str) -> str:
    img_re = re.compile(
        r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>\s*<p>(<em>Figure \d+\..*?)</p>',
        re.S,
    )

    def repl_fig(m: re.Match[str]) -> str:
        alt, src, cap = m.group(1), m.group(2), m.group(3)
        img_path = (BASE_DIR / src).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Missing figure image: {src}")
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        cls = "fig-block fig-tall" if "fig5_" in src else "fig-block"
        return (
            f'<div class="{cls}">'
            f'<img alt="{alt}" src="data:image/png;base64,{b64}" />'
            f'<p class="fig-caption">{cap}</p>'
            f'</div>'
        )

    out = img_re.sub(repl_fig, html)
    # Fallback for any remaining local img tags
    rem_re = re.compile(r'<img([^>]+)src="([^"]+)"([^>]*)>')

    def repl_rem(m: re.Match[str]) -> str:
        src = m.group(2)
        if src.startswith("data:") or src.startswith("http"):
            return m.group(0)
        img_path = (BASE_DIR / src).resolve()
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f'<img{m.group(1)}src="data:image/png;base64,{b64}"{m.group(3)}>'

    return rem_re.sub(repl_rem, out)


def main() -> int:
    md_text = MD_PATH.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "smarty"],
    )
    html_body = embed_images_as_base64(html_body)
    # Prevent orphan table titles separated from their tables across page breaks
    html_body = re.sub(
        r'<p>(<strong>Table \d+\..*?</strong>)</p>',
        r'<p class="table-title">\1</p>',
        html_body,
        flags=re.S,
    )
    # Wrap References list for crisp compact bibliography typography
    html_body = re.sub(
        r'(<h2[^>]*>\d+\.\s*References</h2>\s*<ol>.*</ol>)',
        r'<div class="refs">\1</div>',
        html_body,
        flags=re.S,
    )

    full_html = (
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<title>FLT3 Translational Pharmacology Preprint</title>\n"
        f"<style>{PRINT_CSS}</style>\n</head>\n<body>\n{html_body}\n</body>\n</html>\n"
    )
    HTML_CACHE.write_text(full_html, encoding="utf-8")

    # Verify zero file:// URIs in built HTML
    assert "file://" not in full_html, "Unexpected file:// URI found in HTML!"

    chrome = find_chrome()
    cmd = [
        chrome,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-default-apps",
        "--disable-sync",
        "--no-first-run",
        "--disable-extensions",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        f"file://{HTML_CACHE}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not PDF_PATH.exists():
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Headless Chrome PDF build failed (rc={proc.returncode})")

    print(f"Built {PDF_PATH.name}: {PDF_PATH.stat().st_size:,} bytes (exit code 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
