"""Smoke test on an isolated temporary page with no user storage."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as w:
    browser = w.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1100, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path(sys.argv[1]).resolve().as_uri())
    page.get_by_role("button", name="猎人 0/").click(timeout=3000)
    page.locator("article").first.get_by_text("第 1 幕", exact=False).first.click(
        timeout=3000
    )
    page.locator("details.pick summary").first.click(timeout=3000)
    page.locator("details.pick button").first.click(timeout=3000)
    page.locator("textarea").fill("校验")
    page.locator("aside button").first.click()
    page.reload()
    with page.expect_download() as info:
        page.get_by_text("导出评分与备注", exact=False).click()
    data = json.loads(info.value.path().read_text())
    assert (
        list(data["ratings"].values()) == [0]
        and list(data["notes"].values()) == ["校验"]
        and list(data["choices"].values()) == [0]
    )
    page.set_viewport_size({"width": 390, "height": 800})
    assert page.evaluate("document.body.scrollWidth<=innerWidth")
    assert not errors, errors
    print("passed", data["version"])
    browser.close()
