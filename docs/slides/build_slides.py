"""Build a standalone HTML and a PDF from a Slides deck's files (deck.json, deck.css, slides/*.html, assets/)."""

import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

deck_dir = Path(sys.argv[1]).resolve()
out_name = sys.argv[2]

deck = json.loads((deck_dir / "deck.json").read_text(encoding="utf-8"))
css = (deck_dir / "deck.css").read_text(encoding="utf-8")
assets = {p.stem: p.name for p in (deck_dir / "assets").glob("*")}
fonts = "".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in deck["faces"].values() if "href" in f)

sections = []
for sid in deck["order"]:
    html = (deck_dir / "slides" / f"{sid}.html").read_text(encoding="utf-8")
    html = re.sub(r"/_blob/([0-9a-f]+)", lambda m: "assets/" + assets[m.group(1)], html)
    sections.append(html)

page = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>{deck["title"]}</title>
{fonts}
<style>
{css}
@page {{ size: 1920px 1080px; margin: 0; }}
html, body {{ margin: 0; padding: 0; background: #2b2b2b; }}
section {{ width: 1920px; height: 1080px; box-sizing: border-box; position: relative; overflow: hidden;
          margin: 0 auto 24px; break-after: page; }}
section > aside {{ display: none; }}
.anim {{ animation: none !important; }}
@media print {{ section {{ margin: 0; }} }}
</style></head><body>
{"".join(sections)}
</body></html>"""
html_path = deck_dir / "index.html"
html_path.write_text(page, encoding="utf-8")

with sync_playwright() as pw:
    chrome = Path("/usr/bin/google-chrome")
    browser = pw.chromium.launch(executable_path=str(chrome)) if chrome.exists() else pw.chromium.launch()
    pg = browser.new_page(viewport={"width": 1920, "height": 1080})
    pg.goto(html_path.as_uri(), wait_until="networkidle")
    pg.evaluate("document.fonts.ready")
    pg.pdf(path=str(deck_dir / f"{out_name}.pdf"), width="1920px", height="1080px", print_background=True)
    browser.close()
print("built", out_name, len(sections), "slides")
