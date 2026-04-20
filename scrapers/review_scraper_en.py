import re
import time
from typing import List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

from scrapers.review_scraper_uk import CarReview, save_reviews
from settings import (
    EN_REVIEWS_JSON,
    HEADERS,
    MAX_EN_REVIEWS,
    REQUEST_TIMEOUT_SEC,
    SCRAPE_DELAY_SEC,
    SCRAPED_DIR,
)

PARKERS_BASE = "https://www.parkers.co.uk"

SEEDS: List[Tuple[str, str, str]] = [
    ("sedan", "bmw", "3-series"),
    ("sedan", "audi", "a4"),
    ("sedan", "mercedes-benz", "c-class"),
    ("sedan", "volkswagen", "passat"),
    ("sedan", "ford", "mondeo"),
    ("sedan", "jaguar", "xe"),
    ("hatchback", "volkswagen", "golf"),
    ("hatchback", "ford", "focus"),
    ("hatchback", "vauxhall", "corsa"),
    ("hatchback", "toyota", "yaris"),
    ("hatchback", "honda", "civic"),
    ("hatchback", "audi", "a3"),
    ("suv_crossover", "toyota", "rav4"),
    ("suv_crossover", "nissan", "qashqai"),
    ("suv_crossover", "bmw", "x3"),
    ("suv_crossover", "mazda", "cx-5"),
    ("suv_crossover", "volvo", "xc60"),
    ("suv_crossover", "kia", "sportage"),
]

_GEN_CATEGORY_HINTS = {
    "sedan": ("saloon", "sedan", "coupe", "cabriolet", "convertible", "compact"),
    "hatchback": (
        "hatchback",
        "gti",
        "gtd",
        "gte",
        "rs",
        "st",
        "sportback",
        "estate",
        "touring",
        "alltrack",
        "sv",
        "plus",
        "active",
    ),
    "suv_crossover": ("suv", "station-wagon", "crossover", "mpv"),
}


def _http_get(url: str) -> Optional[requests.Response]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT_SEC)
        if r.status_code != 200:
            return None
        return r
    except requests.RequestException:
        return None


def _list_generations(brand: str, model: str) -> List[str]:
    url = f"{PARKERS_BASE}/{brand}/{model}/owner-reviews/"
    r = _http_get(url)
    if not r:
        return []
    gens = re.findall(
        rf"/{re.escape(brand)}/{re.escape(model)}/([a-z0-9-]+)/owner-reviews/",
        r.text,
    )
    seen, out = set(), []
    for g in gens:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return out


def _match_category(gen_slug: str, wanted: str) -> bool:
    hints = _GEN_CATEGORY_HINTS[wanted]
    return any(h in gen_slug for h in hints)


def _year_from_gen(gen_slug: str) -> str:
    m = re.search(r"(\d{4})", gen_slug)
    return m.group(1) if m else ""


def _list_review_urls(
    brand: str, model: str, gen: str, max_pages: int = 3
) -> List[str]:
    prefix = f"/{brand}/{model}/{gen}/"
    seen, out = set(), []
    for page in range(1, max_pages + 1):
        url = f"{PARKERS_BASE}{prefix}owner-reviews/"
        if page > 1:
            url += f"?page={page}"
        r = _http_get(url)
        if not r:
            break
        soup = BeautifulSoup(r.text, "html.parser")
        links = soup.find_all("a", class_="panel__primary-link", href=True)
        page_new = 0
        for a in links:
            href = a["href"]
            if not href.startswith(prefix) or "/owner-reviews/" not in href:
                continue
            tail = href[len(prefix) :].rstrip("/").split("/")
            if len(tail) < 3 or tail[-2] != "owner-reviews":
                continue
            full = PARKERS_BASE + href
            if full in seen:
                continue
            seen.add(full)
            out.append(full)
            page_new += 1
        if page_new == 0:
            break
        time.sleep(SCRAPE_DELAY_SEC * 0.3)
    return out


def _parse_review(url: str) -> Optional[dict]:
    r = _http_get(url)
    if not r:
        return None
    soup = BeautifulSoup(r.text, "html.parser")

    h1 = soup.find("h1", class_="main-heading__title")
    title = h1.get_text(" ", strip=True) if h1 else ""

    body_text = ""
    for box in soup.find_all("div", class_="content-box__content"):
        heading = box.find_previous("h2", class_="content-box__heading__text")
        if heading and "own words" in heading.get_text(strip=True).lower():
            body_text = box.get_text(" ", strip=True)
            break
    if not body_text:
        q = soup.find("div", class_="quotation")
        if q:
            body_text = q.get_text(" ", strip=True)

    rating = 0.0
    stars = soup.find("span", class_="star-rating__stars")
    if stars and stars.get("title"):
        m = re.match(r"([\d.]+)\s*out of\s*5", stars["title"])
        if m:
            rating = float(m.group(1))

    if not body_text or not title:
        return None

    return {"title": title, "review_text": body_text, "rating": rating}


def scrape_english_reviews() -> List[CarReview]:
    reviews: List[CarReview] = []

    per_seed_cap = max(1, MAX_EN_REVIEWS // len(SEEDS) + 1)

    for category, brand, model in SEEDS:
        if len(reviews) >= MAX_EN_REVIEWS:
            break
        print(f"[INFO] {brand}/{model} ({category})")
        seed_start = len(reviews)

        gens = _list_generations(brand, model)
        time.sleep(SCRAPE_DELAY_SEC * 0.5)
        if not gens:
            print(f"no generations found")
            continue

        matching = [g for g in gens if _match_category(g, category)]
        gens_to_use = (matching or gens)[:3]

        for gen in gens_to_use:
            if len(reviews) - seed_start >= per_seed_cap:
                break
            if len(reviews) >= MAX_EN_REVIEWS:
                break
            year = _year_from_gen(gen)
            urls = _list_review_urls(brand, model, gen)
            time.sleep(SCRAPE_DELAY_SEC * 0.5)

            for rurl in urls:
                if len(reviews) - seed_start >= per_seed_cap:
                    break
                if len(reviews) >= MAX_EN_REVIEWS:
                    break
                try:
                    data = _parse_review(rurl)
                except Exception as e:
                    print(f"error {rurl}: {e}")
                    continue
                if not data:
                    continue

                pretty_brand = brand.replace("-", " ").title()
                pretty_model = (
                    model.replace("-", " ").upper()
                    if len(model) <= 3
                    else model.replace("-", " ").title()
                )
                title = f"{pretty_brand} {pretty_model} {year}".strip()

                reviews.append(
                    CarReview(
                        brand=pretty_brand,
                        model=pretty_model,
                        year=year,
                        category=category,
                        title=title,
                        review_text=data["review_text"],
                        rating=data["rating"],
                        url=rurl,
                    )
                )
                time.sleep(SCRAPE_DELAY_SEC * 0.5)

    print(f"[OK] Scraped {len(reviews)} English reviews")
    return reviews


def main() -> None:
    reviews = scrape_english_reviews()
    save_reviews(reviews, SCRAPED_DIR, EN_REVIEWS_JSON)


if __name__ == "__main__":
    main()
