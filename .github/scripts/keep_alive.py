"""Open the Streamlit Community Cloud app and wake it up if it is asleep.

Usage: python .github/scripts/keep_alive.py [URL]

The script loads the app in headless Chromium. If a button whose text contains
"get this app back up" is shown (on the page or inside an iframe), it clicks it
and waits for the app to start. An app that is already awake is a success.
Only a failure to load the page at all gives a non-zero exit code.
"""

import sys

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

DEFAULT_URL = "https://mks-hack-dashboard.streamlit.app/"
WAKE_TEXT = "get this app back up"


def find_wake_button(page):
    """Return the first visible wake-up button on the page or in any frame, or None."""
    for frame in page.frames:
        try:
            button = frame.get_by_role("button", name=WAKE_TEXT, exact=False)
            if button.count() > 0 and button.first.is_visible():
                return button.first
        except PlaywrightError:
            continue
    return None


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=90_000)
        except PlaywrightError as exc:
            print(f"Could not load {url}: {exc}")
            browser.close()
            return 1

        # Give the sleep page or the app shell time to render.
        page.wait_for_timeout(15_000)

        button = find_wake_button(page)
        if button is None:
            print("No wake-up button found; the app is awake.")
        else:
            print("The app is asleep; clicking the wake-up button.")
            try:
                button.click(timeout=30_000)
            except PlaywrightError as exc:
                print(f"Click failed: {exc}")
            # Wait for the app to restart (usually 30 seconds to a few minutes).
            for _ in range(12):
                page.wait_for_timeout(15_000)
                if find_wake_button(page) is None:
                    break
            print("Waited for the app to start.")

        print(f"Final page title: {page.title()!r}")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
