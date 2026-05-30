from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup

url = "https://www.datacamp.com/doc/mysql/mysql-avg"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)

    page = browser.new_page(
        user_agent=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    )

    page.goto(url, wait_until="domcontentloaded", timeout=60000)

    # Optional: give JavaScript a little time
    page.wait_for_timeout(3000)

    html = page.content()
    browser.close()

soup = BeautifulSoup(html, "html.parser")

for tag in soup(["script", "style", "noscript"]):
    tag.decompose()

raw_text = soup.get_text(separator=" ", strip=True)

print(raw_text[:1000])