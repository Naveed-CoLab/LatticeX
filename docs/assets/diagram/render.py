"""Render the system diagram to PNG, light and dark.

    pip install playwright && python -m playwright install chromium
    python docs/assets/diagram/render.py

Writes docs/assets/system_diagram_light.png and system_diagram_dark.png next to this folder.
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SRC = HERE / "system_diagram.html"
OUT = HERE.parent

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 2100, "height": 1190}, device_scale_factor=1.5)
    for theme, query in (("light", ""), ("dark", "?dark")):
        page.goto(SRC.as_uri() + query)
        page.wait_for_selector("body[data-ready='1']")
        page.screenshot(path=str(OUT / f"system_diagram_{theme}.png"))
        print("wrote", OUT / f"system_diagram_{theme}.png")
    browser.close()
