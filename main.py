import os

from analysis import main as analysis_main
from scrapers.car_scraper import main as scrape_main
from scrapers.review_scraper_en import main as review_en_main
from scrapers.review_scraper_uk import main as review_uk_main
from sentiment import main as sentiment_main
from settings import DATASETS_DIR, MODELS_DIR, OUTPUT_DIR, SCRAPED_DIR


def main():
    for d in (SCRAPED_DIR, DATASETS_DIR, MODELS_DIR, OUTPUT_DIR):
        os.makedirs(d, exist_ok=True)

    # Task 1: Web scraping car listings + reviews
    print("Task 1: Web Scraping")
    scrape_main()
    review_uk_main()
    review_en_main()

    # Task 2: Comparative analysis with neural network
    print("\nTask 2: Comparative Analysis with NN")
    analysis_main()

    # Task 3: Sentiment analysis with LSTM
    print("\nTask 3: Sentiment Analysis with LSTM")
    sentiment_main()

    print("\nDone. Data in data/, results in output/")


if __name__ == "__main__":
    main()
