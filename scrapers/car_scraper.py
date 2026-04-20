import dataclasses
import json
import os
import re
import time
from typing import List

import requests
from bs4 import BeautifulSoup

from settings import (
    AUTORIA_BODY_IDS,
    AUTORIA_DETAIL_API,
    AUTORIA_SEARCH_API,
    CATEGORIES,
    HEADERS,
    LISTINGS_JSON,
    MAX_LISTINGS_PER_CATEGORY,
    OLX_API_URL,
    OLX_BODY_KEYS,
    REQUEST_TIMEOUT_SEC,
    RST_BASE_URL,
    RST_BODY_IDS,
    RST_LISTINGS_URL,
    SCRAPE_DELAY_SEC,
    SCRAPED_DIR,
)


@dataclasses.dataclass(frozen=True)
class CarListing:
    source: str
    category: str
    brand: str
    model: str
    year: int
    price_usd: int
    url: str


def fetch(url: str, params: dict = None) -> requests.Response:
    r = requests.get(url, headers=HEADERS, params=params, timeout=REQUEST_TIMEOUT_SEC)
    r.raise_for_status()
    return r


# autoria
def scrape_autoria(category: str) -> List[CarListing]:
    body_id = AUTORIA_BODY_IDS[category]
    params = {
        "categories.main.id": "1",
        "body_id": str(body_id),
        "countpage": str(MAX_LISTINGS_PER_CATEGORY),
        "page": "0",
    }

    r = fetch(AUTORIA_SEARCH_API, params=params)
    data = r.json()

    ids = [
        item["id"]
        for item in data.get("result", {})
        .get("search_result_common", {})
        .get("data", [])
        if isinstance(item, dict) and item.get("type") == "UsedAuto"
    ]

    listings = []
    seen_ids = set()
    for car_id in ids[:MAX_LISTINGS_PER_CATEGORY]:
        if car_id in seen_ids:
            continue
        seen_ids.add(car_id)
        try:
            detail_url = AUTORIA_DETAIL_API.format(id=car_id)
            dr = fetch(detail_url)
            info = dr.json()

            brand = info.get("markName", "")
            model = info.get("modelName", "")
            year = info.get("autoData", {}).get("year", 0)
            price = info.get("USD", 0)
            link = "https://auto.ria.com" + info.get("linkToView", "")

            if not brand or not price:
                continue

            listings.append(
                CarListing(
                    source="autoria",
                    category=category,
                    brand=brand,
                    model=model,
                    year=int(year),
                    price_usd=int(price),
                    url=link,
                )
            )
        except Exception as e:
            print(f"Error occured while parsing {car_id}: {e}")
        time.sleep(SCRAPE_DELAY_SEC * 0.3)

    return listings


# rst
def _rst_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    session.get(RST_BASE_URL, timeout=REQUEST_TIMEOUT_SEC)
    return session


def _parse_rst_cards(html: str) -> List[dict]:
    soup = BeautifulSoup(html, "html.parser")
    results = []
    for card in soup.find_all(class_="car-i"):
        link_tag = card.find("a", href=True)
        if not link_tag:
            continue

        name = link_tag.get_text().strip()
        href = link_tag["href"]
        text = card.get_text()

        price_match = re.search(r"\$([\d']+)", text)
        year_match = re.search(r"(\d{4})\s*р", text)

        if not price_match:
            continue

        price = int(price_match.group(1).replace("'", ""))
        year = int(year_match.group(1)) if year_match else 0

        # Split brand and model from name like "TOYOTA RAV4"
        parts = re.sub(r"[•\s]+", " ", name).strip().split(None, 1)
        brand = parts[0].title() if parts else name
        model = parts[1].strip() if len(parts) > 1 else ""

        results.append(
            {
                "brand": brand,
                "model": model,
                "year": year,
                "price_usd": price,
                "url": "https://rst.ua" + href if href.startswith("/") else href,
            }
        )
    return results


def scrape_rst(category: str) -> List[CarListing]:
    session = _rst_session()
    body_id = RST_BODY_IDS[category]

    try:
        r = session.get(
            RST_LISTINGS_URL,
            params={"body[]": str(body_id)},
            timeout=REQUEST_TIMEOUT_SEC,
        )
        r.encoding = "windows-1251"
        cards = _parse_rst_cards(r.text)
    except Exception as e:
        print(f"Error occured while parsing: {e}")
        return []

    listings = []
    seen_urls = set()
    for card in cards[:MAX_LISTINGS_PER_CATEGORY]:
        if card["url"] in seen_urls:
            continue
        seen_urls.add(card["url"])

        listings.append(
            CarListing(
                source="rst",
                category=category,
                brand=card["brand"],
                model=card["model"],
                year=card["year"],
                price_usd=card["price_usd"],
                url=card["url"],
            )
        )

    return listings


# olx
def scrape_olx(category: str) -> List[CarListing]:
    body_key = OLX_BODY_KEYS[category]

    try:
        params = {
            "category_id": "108",
            "filter_enum_car_body": body_key,
            "limit": str(MAX_LISTINGS_PER_CATEGORY),
            "sort_by": "created_at:desc",
        }
        r = requests.get(
            OLX_API_URL,
            params=params,
            headers={
                "User-Agent": HEADERS["User-Agent"],
                "Accept": "application/json",
            },
            timeout=REQUEST_TIMEOUT_SEC,
        )
        r.raise_for_status()
        data = r.json()
        items = data.get("data", [])
    except Exception as e:
        print(f"Error occured while parsing: {e}")
        return []

    listings = []
    seen_ids = set()
    for item in items:
        item_id = item.get("id")
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)

        params_list = item.get("params", [])
        price_p = next((p for p in params_list if p["key"] == "price"), None)
        model_p = next((p for p in params_list if p["key"] == "model"), None)
        year_p = next((p for p in params_list if p["key"] == "motor_year"), None)

        if not price_p:
            continue

        price_val = price_p["value"]
        currency = price_val.get("currency", "UAH")
        price = price_val.get("value", 0)

        if currency == "UAH":
            price = int(price / 43.5)
        else:
            price = int(price)

        model_name = model_p["value"]["label"].strip() if model_p else ""
        year_str = year_p["value"]["label"].strip() if year_p else "0"
        year = int(re.sub(r"\D", "", year_str) or 0)

        title = item.get("title", "")
        brand = ""
        if model_name:
            words = title.split()
            for i, w in enumerate(words):
                if model_name.lower() in w.lower() and i > 0:
                    brand = words[i - 1]
                    break
        if not brand:
            brand = title.split()[0] if title else "Unknown"
        brand = re.sub(r"^(Продам|продам|ПРОДАМ)\s*", "", brand).strip()
        if not brand:
            brand = "Unknown"

        listings.append(
            CarListing(
                source="olx",
                category=category,
                brand=brand.title(),
                model=model_name,
                year=year,
                price_usd=price,
                url=item.get("url", ""),
            )
        )

    return listings


# main
def scrape_all() -> List[CarListing]:
    all_listings = []
    scrapers = [
        ("auto.ria.com", scrape_autoria),
        ("rst.ua", scrape_rst),
        ("olx.ua", scrape_olx),
    ]

    for platform_name, scraper_fn in scrapers:
        seen_urls = set()
        for category in CATEGORIES:
            print(f"[INFO] Scraping {platform_name} / {category}")
            try:
                items = scraper_fn(category)
                unique = [it for it in items if it.url not in seen_urls]
                seen_urls.update(it.url for it in unique)
                all_listings.extend(unique)
                print(f"Got {len(unique)} listings")
            except Exception as e:
                print(f"Error occured: {e}")
            time.sleep(SCRAPE_DELAY_SEC)

    return all_listings


def save(listings: List[CarListing], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, LISTINGS_JSON)
    data = [dataclasses.asdict(x) for x in listings]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved {len(listings)} listings to {path}")


def main() -> None:
    listings = scrape_all()
    save(listings, SCRAPED_DIR)


if __name__ == "__main__":
    main()
