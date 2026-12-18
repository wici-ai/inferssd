#!/usr/bin/env python3
"""Capture the English and Simplified Chinese release posters separately."""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def capture(folder, executable):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=executable)
        try:
            page = browser.new_page(viewport={"width": 1200, "height": 720}, device_scale_factor=2,
                                    locale="zh-CN", offline=True)
            for lang in ("en", "zh-CN"):
                page.goto((folder / f"poster.{lang}.html").resolve().as_uri())
                page.evaluate("document.fonts.ready")
                if page.locator("html").get_attribute("lang") != lang:
                    raise ValueError("Poster language mismatch")
                page.screenshot(path=str(folder / f"poster.{lang}.png"), full_page=True)
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--executable", help="Use an existing Chromium installation for a local test")
    args = parser.parse_args()
    capture(args.folder, args.executable)
