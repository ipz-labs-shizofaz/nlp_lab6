import dataclasses
import json
import os
import re
import time
from typing import List

import requests
from bs4 import BeautifulSoup

from settings import (
    AUTORIA_REVIEWS_URL,
    HEADERS,
    MAX_REVIEW_PAGES,
    REQUEST_TIMEOUT_SEC,
    REVIEWS_JSON,
    SCRAPE_DELAY_SEC,
    SCRAPED_DIR,
)


@dataclasses.dataclass(frozen=True)
class CarReview:
    brand: str
    model: str
    year: str
    category: str
    title: str
    review_text: str
    rating: float
    url: str


# review scraping
def _get_review_links(page: int = 1) -> List[dict]:
    url = AUTORIA_REVIEWS_URL
    params = {"page": str(page)} if page > 1 else {}
    r = requests.get(url, headers=HEADERS, params=params, timeout=REQUEST_TIMEOUT_SEC)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    reviews = []
    seen = set()
    for card in soup.find_all(class_="reviews-car-card_i"):
        link = card.find("a", href=re.compile(r"/reviews/\w+/\w+/\d+"))
        if not link:
            continue
        href = link["href"]
        if href in seen:
            continue
        seen.add(href)

        title = link.get_text().strip()
        if not title:
            continue

        if not href.startswith("http"):
            href = "https://auto.ria.com" + href
        reviews.append({"url": href, "title": title})

    return reviews


def _parse_review_page(url: str) -> dict:
    r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT_SEC)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    # Review text (p.item holds just the review, excludes author/date in div.author-review)
    review_div = soup.find(class_="review-text")
    review_p = review_div.find("p", class_="item") if review_div else None
    review_text = review_p.get_text().strip() if review_p else ""

    # Rating (first one is the overall rating)
    rating_el = soup.find(class_=lambda c: c and "rat-val" in c)
    rating = float(rating_el.get_text().strip()) if rating_el else 0.0

    # Body type from initialState
    body_id = 0
    state_match = re.search(r"window\.initialState=(\{.*?\});", r.text)
    if state_match:
        try:
            import json as _json

            state = _json.loads(state_match.group(1))
            body_id = state.get("params", {}).get("bodyId", 0)
        except (ValueError, KeyError):
            pass

    return {"review_text": review_text, "rating": rating, "body_id": body_id}


# auto.ria.com bodyId -> category
_BODY_ID_TO_CATEGORY = {
    3: "sedan",  # sedan
    4: "hatchback",  # hatchback
    2: "hatchback",  # wagon
    5: "suv_crossover",
    8: "suv_crossover",
    6: "sedan",  # coupe
    7: "sedan",  # minivan
}


def _classify_category(body_id: int) -> str:
    return _BODY_ID_TO_CATEGORY.get(body_id, "sedan")


def _extract_brand_model_year(title: str) -> tuple:
    # title like "Acura MDX 2009" or "Toyota Yaris 2012"
    year_match = re.search(r"(\d{4})", title)
    year = year_match.group(1) if year_match else ""
    name = re.sub(r"\d{4}", "", title).strip()
    parts = name.split(None, 1)
    brand = parts[0] if parts else ""
    model = parts[1].strip() if len(parts) > 1 else ""
    return brand, model, year


def scrape_reviews() -> List[CarReview]:
    all_reviews = []
    seen_urls = set()

    for page in range(1, MAX_REVIEW_PAGES + 1):
        print(f"[INFO] Scraping reviews page {page}")
        try:
            links = _get_review_links(page)
        except Exception as e:
            print(f"Error getting review links page {page}: {e}")
            continue

        for link_info in links:
            url = link_info["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)

            try:
                detail = _parse_review_page(url)
                if not detail["review_text"]:
                    continue

                brand, model, year = _extract_brand_model_year(link_info["title"])
                category = _classify_category(detail["body_id"])

                all_reviews.append(
                    CarReview(
                        brand=brand,
                        model=model,
                        year=year,
                        category=category,
                        title=link_info["title"],
                        review_text=detail["review_text"],
                        rating=detail["rating"],
                        url=url,
                    )
                )
            except Exception as e:
                print(f"Error parsing review {url}: {e}")
            time.sleep(SCRAPE_DELAY_SEC * 0.5)

    print(f"[OK] Scraped {len(all_reviews)} reviews")
    return all_reviews


def save_reviews(reviews: List[CarReview], out_dir: str, filename: str = REVIEWS_JSON) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    data = [dataclasses.asdict(r) for r in reviews]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved {len(reviews)} reviews to {path}")


def main() -> None:
    reviews = scrape_reviews()
    save_reviews(reviews, SCRAPED_DIR)


if __name__ == "__main__":
    main()
