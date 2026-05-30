from tokenizer import SimpleTokenizerV1
import re
import requests
from bs4 import BeautifulSoup

url = "https://www.datacamp.com/doc/mysql/mysql-avg"

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

response = requests.get(url, headers=headers, timeout=30)

print("Status Code:", response.status_code)

response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")

# Remove unwanted tags
for tag in soup(["script", "style", "noscript"]):
    tag.decompose()

raw_text = soup.get_text(separator=" ", strip=True)

print(raw_text[:1000])  # first 1000 chars