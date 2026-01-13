# Scrape customer reviews from Reddit and Trustpilot

import os
import sys
import time
import json
import re
from pathlib import Path
from datetime import datetime
import pandas as pd
import requests
from bs4 import BeautifulSoup
from typing import List, Dict
import praw
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Configuration
DATA_SCRAPED_DIR = project_root / "data" / "scraped"
DATA_SCRAPED_DIR.mkdir(parents=True, exist_ok=True)

# Headers for web requests
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

class RedditScraper:
    

    def __init__(self):
        
        self.reddit = None
        self.setup_credentials()

    def setup_credentials(self):
        
        try:
            from dotenv import load_dotenv
            load_dotenv()

            client_id = os.getenv('REDDIT_CLIENT_ID')
            client_secret = os.getenv('REDDIT_CLIENT_SECRET')
            user_agent = os.getenv('REDDIT_USER_AGENT', 'MintMobileChurnAnalysis/1.0')

            if client_id and client_secret:
                self.reddit = praw.Reddit(
                    client_id=client_id,
                    client_secret=client_secret,
                    user_agent=user_agent
                )
                print("✓ Reddit API authenticated successfully")
            else:
                print("\n" + "="*70)
                print("REDDIT API CREDENTIALS NOT FOUND")
                print("="*70)
                print("\nTo scrape Reddit, create a .env file with:")
                print("REDDIT_CLIENT_ID=your_client_id")
                print("REDDIT_CLIENT_SECRET=your_client_secret")
                print("REDDIT_USER_AGENT=MintMobileChurnAnalysis/1.0")
                print("\nGet credentials from: https://www.reddit.com/prefs/apps")
                print("="*70 + "\n")

        except Exception as e:
            print(f"Error setting up Reddit credentials: {e}")

    def scrape_subreddit(self, subreddit_name="mintmobile", limit=500):
        
        if not self.reddit:
            print("Reddit API not authenticated. Skipping Reddit scraping.")
            return []

        print(f"\nScraping r/{subreddit_name}...")
        reviews = []

        try:
            subreddit = self.reddit.subreddit(subreddit_name)

            # Scrape top posts
            for post in tqdm(subreddit.top(time_filter='all', limit=limit), desc="Scraping posts"):
                # Extract post data
                review_data = {
                    'source': 'Reddit',
                    'title': post.title,
                    'text': post.selftext,
                    'score': post.score,
                    'num_comments': post.num_comments,
                    'created_utc': datetime.fromtimestamp(post.created_utc).isoformat(),
                    'url': f"https://reddit.com{post.permalink}",
                    'author': str(post.author),
                    'flair': post.link_flair_text
                }
                reviews.append(review_data)

                # Get top comments for each post
                post.comments.replace_more(limit=0)
                for comment in post.comments.list()[:10]:  # Top 10 comments per post
                    comment_data = {
                        'source': 'Reddit',
                        'title': f"Comment on: {post.title}",
                        'text': comment.body,
                        'score': comment.score,
                        'num_comments': 0,
                        'created_utc': datetime.fromtimestamp(comment.created_utc).isoformat(),
                        'url': f"https://reddit.com{post.permalink}",
                        'author': str(comment.author),
                        'flair': None
                    }
                    reviews.append(comment_data)

                time.sleep(0.5)  # Rate limiting

            print(f"✓ Scraped {len(reviews)} posts and comments from Reddit")
            return reviews

        except Exception as e:
            print(f"Error scraping Reddit: {e}")
            return reviews

class TrustpilotScraper:
    

    def __init__(self):
        self.base_url = "https://www.trustpilot.com/review/mintmobile.com"

    def scrape_reviews(self, max_pages=10):
        
        print("\nScraping Trustpilot reviews...")
        reviews = []

        try:
            for page in tqdm(range(1, max_pages + 1), desc="Scraping pages"):
                url = f"{self.base_url}?page={page}"
                response = requests.get(url, headers=HEADERS)

                if response.status_code != 200:
                    print(f"Failed to fetch page {page}: Status {response.status_code}")
                    continue

                soup = BeautifulSoup(response.content, 'html.parser')

                # Find all review cards
                review_cards = soup.find_all('article', {'class': re.compile('paper_paper')})

                if not review_cards:
                    print(f"No more reviews found at page {page}")
                    break

                for card in review_cards:
                    try:
                        # Extract review data
                        title_elem = card.find('h2', {'class': re.compile('typography_heading')})
                        text_elem = card.find('p', {'class': re.compile('typography_body')})
                        rating_elem = card.find('div', {'class': re.compile('star-rating_starRating')})
                        date_elem = card.find('time')

                        review_data = {
                            'source': 'Trustpilot',
                            'title': title_elem.get_text(strip=True) if title_elem else '',
                            'text': text_elem.get_text(strip=True) if text_elem else '',
                            'rating': rating_elem.get('data-service-review-rating') if rating_elem else None,
                            'date': date_elem.get('datetime') if date_elem else None,
                            'url': self.base_url
                        }

                        reviews.append(review_data)

                    except Exception as e:
                        print(f"Error parsing review: {e}")
                        continue

                time.sleep(2)  # Rate limiting

            print(f"✓ Scraped {len(reviews)} reviews from Trustpilot")
            return reviews

        except Exception as e:
            print(f"Error scraping Trustpilot: {e}")
            return reviews

class GoogleReviewsScraper:
    

    def __init__(self):
        self.place_id = None  # Mint Mobile's Google Place ID

    def scrape_reviews(self):
        
        print("\nGoogle Reviews scraping...")
        print("\n" + "="*70)
        print("GOOGLE REVIEWS SCRAPING")
        print("="*70)
        print("\nGoogle Reviews scraping requires one of the following:")
        print("1. Selenium WebDriver (more complex but free)")
        print("2. Google Places API (requires API key)")
        print("3. Third-party service like Outscraper or ScrapingBee")
        print("\nFor this project, we recommend focusing on Reddit and Trustpilot,")
        print("which provide sufficient customer feedback for analysis.")
        print("="*70 + "\n")

        return []

def save_reviews(reviews: List[Dict], filename: str):
    
    if not reviews:
        print(f"No reviews to save for {filename}")
        return

    df = pd.DataFrame(reviews)

    # Save as CSV
    csv_path = DATA_SCRAPED_DIR / f"{filename}.csv"
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"✓ Saved to: {csv_path}")

    # Save as JSON
    json_path = DATA_SCRAPED_DIR / f"{filename}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(reviews, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved to: {json_path}")

def combine_all_reviews():
    
    all_files = list(DATA_SCRAPED_DIR.glob("*.csv"))

    if not all_files:
        print("No scraped data found to combine")
        return

    print("\nCombining all scraped reviews...")
    dfs = []
    for file in all_files:
        if file.name != "all_reviews.csv":
            df = pd.read_csv(file)
            dfs.append(df)

    if dfs:
        combined_df = pd.concat(dfs, ignore_index=True)
        combined_path = DATA_SCRAPED_DIR / "all_reviews.csv"
        combined_df.to_csv(combined_path, index=False, encoding='utf-8')
        print(f"✓ Combined {len(combined_df)} reviews saved to: {combined_path}")
        print(f"\nBreakdown by source:")
        print(combined_df['source'].value_counts())

def main():
    
    print("\n" + "="*70)
    print("MINT MOBILE REVIEWS - WEB SCRAPING")
    print("="*70 + "\n")

    all_reviews = []

    # Scrape Reddit
    print("\n[1/3] SCRAPING REDDIT")
    print("-" * 70)
    reddit_scraper = RedditScraper()
    reddit_reviews = reddit_scraper.scrape_subreddit(limit=500)
    if reddit_reviews:
        save_reviews(reddit_reviews, "reddit_reviews")
        all_reviews.extend(reddit_reviews)

    # Scrape Trustpilot
    print("\n[2/3] SCRAPING TRUSTPILOT")
    print("-" * 70)
    trustpilot_scraper = TrustpilotScraper()
    trustpilot_reviews = trustpilot_scraper.scrape_reviews(max_pages=10)
    if trustpilot_reviews:
        save_reviews(trustpilot_reviews, "trustpilot_reviews")
        all_reviews.extend(trustpilot_reviews)

    # Google Reviews (placeholder)
    print("\n[3/3] GOOGLE REVIEWS")
    print("-" * 70)
    google_scraper = GoogleReviewsScraper()
    google_reviews = google_scraper.scrape_reviews()

    # Combine all reviews
    combine_all_reviews()

    print("\n" + "="*70)
    print("WEB SCRAPING COMPLETE")
    print("="*70)
    print(f"\nTotal reviews collected: {len(all_reviews)}")
    print(f"Data saved to: {DATA_SCRAPED_DIR}")
    print("\nNext step: Run sentiment analysis on the scraped reviews")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
