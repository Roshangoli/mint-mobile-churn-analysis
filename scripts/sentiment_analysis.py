# Sentiment analysis on customer reviews

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# NLP libraries
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Configuration
DATA_SCRAPED_DIR = project_root / "data" / "scraped"
VIZ_DIR = project_root / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class SentimentAnalyzer:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.vader = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text: str) -> str:
        
        if pd.isna(text):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove mentions and hashtags
        text = re.sub(r'\@\w+|\#\w+', '', text)

        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def analyze_sentiment_vader(self, text: str) -> Dict:
        
        scores = self.vader.polarity_scores(text)

        # Classify sentiment
        if scores['compound'] >= 0.05:
            sentiment = 'positive'
        elif scores['compound'] <= -0.05:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'

        return {
            'vader_positive': scores['pos'],
            'vader_negative': scores['neg'],
            'vader_neutral': scores['neu'],
            'vader_compound': scores['compound'],
            'vader_sentiment': sentiment
        }

    def analyze_sentiment_textblob(self, text: str) -> Dict:
        
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        # Classify sentiment
        if polarity > 0.1:
            sentiment = 'positive'
        elif polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'

        return {
            'textblob_polarity': polarity,
            'textblob_subjectivity': subjectivity,
            'textblob_sentiment': sentiment
        }

    def analyze_all_reviews(self) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("SENTIMENT ANALYSIS")
        print("="*70 + "\n")

        # Combine title and text for analysis
        self.df['full_text'] = (self.df['title'].fillna('') + ' ' +
                                self.df['text'].fillna('')).str.strip()

        # Clean text
        print("Cleaning text...")
        self.df['cleaned_text'] = self.df['full_text'].apply(self.clean_text)

        # Analyze sentiment with VADER
        print("Analyzing sentiment with VADER...")
        vader_results = self.df['full_text'].apply(self.analyze_sentiment_vader)
        vader_df = pd.DataFrame(vader_results.tolist())

        # Analyze sentiment with TextBlob
        print("Analyzing sentiment with TextBlob...")
        textblob_results = self.df['full_text'].apply(self.analyze_sentiment_textblob)
        textblob_df = pd.DataFrame(textblob_results.tolist())

        # Combine results
        self.df = pd.concat([self.df, vader_df, textblob_df], axis=1)

        # Calculate sentiment distribution
        print("\n" + "-"*70)
        print("SENTIMENT DISTRIBUTION (VADER)")
        print("-"*70)
        sentiment_counts = self.df['vader_sentiment'].value_counts()
        for sentiment, count in sentiment_counts.items():
            pct = (count / len(self.df)) * 100
            print(f"  {sentiment.capitalize()}: {count} ({pct:.1f}%)")

        return self.df

    def extract_keywords(self, sentiment: str = None, top_n: int = 20) -> List[tuple]:
        
        if sentiment:
            texts = self.df[self.df['vader_sentiment'] == sentiment]['cleaned_text']
        else:
            texts = self.df['cleaned_text']

        # Tokenize and filter
        all_words = []
        for text in texts:
            if text:
                tokens = word_tokenize(text)
                filtered = [word for word in tokens
                            if word not in self.stop_words and len(word) > 3]
                all_words.extend(filtered)

        # Count frequencies
        word_freq = Counter(all_words)
        return word_freq.most_common(top_n)

    def identify_pain_points(self) -> List[str]:
        
        print("\n" + "="*70)
        print("PAIN POINTS ANALYSIS")
        print("="*70 + "\n")

        # Define pain point keywords
        pain_keywords = {
            'network': ['network', 'signal', 'coverage', 'connection', 'service', 'lte', '5g', 'data'],
            'customer_service': ['support', 'customer', 'representative', 'help', 'service', 'chat', 'phone'],
            'billing': ['charge', 'bill', 'payment', 'refund', 'money', 'cost', 'price'],
            'activation': ['activate', 'port', 'transfer', 'sim', 'esim', 'setup'],
            'speed': ['slow', 'speed', 'throttle', 'fast', 'bandwidth'],
            'reliability': ['drop', 'disconnect', 'unreliable', 'inconsistent', 'fail']
        }

        # Count pain points in negative reviews
        negative_reviews = self.df[self.df['vader_sentiment'] == 'negative']['cleaned_text']

        pain_point_counts = {}
        for category, keywords in pain_keywords.items():
            count = 0
            for text in negative_reviews:
                if any(keyword in text.lower() for keyword in keywords):
                    count += 1
            pain_point_counts[category] = count

        # Sort by frequency
        sorted_pain_points = sorted(pain_point_counts.items(), key=lambda x: x[1], reverse=True)

        print("Common pain points in negative reviews:")
        for pain_point, count in sorted_pain_points:
            pct = (count / len(negative_reviews)) * 100 if len(negative_reviews) > 0 else 0
            print(f"  {pain_point.replace('_', ' ').title()}: {count} mentions ({pct:.1f}%)")

        return sorted_pain_points

    def identify_praise_points(self) -> List[str]:
        
        print("\n" + "="*70)
        print("PRAISE POINTS ANALYSIS")
        print("="*70 + "\n")

        # Define praise keywords
        praise_keywords = {
            'price': ['cheap', 'affordable', 'price', 'value', 'save', 'cost'],
            'service_quality': ['great', 'good', 'excellent', 'amazing', 'fantastic', 'perfect'],
            'ease_of_use': ['easy', 'simple', 'straightforward', 'convenient'],
            'customer_service': ['helpful', 'friendly', 'responsive', 'support'],
            'network': ['coverage', 'network', 'signal', 'connection'],
            'reliability': ['reliable', 'consistent', 'stable', 'dependable']
        }

        # Count praise points in positive reviews
        positive_reviews = self.df[self.df['vader_sentiment'] == 'positive']['cleaned_text']

        praise_point_counts = {}
        for category, keywords in praise_keywords.items():
            count = 0
            for text in positive_reviews:
                if any(keyword in text.lower() for keyword in keywords):
                    count += 1
            praise_point_counts[category] = count

        # Sort by frequency
        sorted_praise_points = sorted(praise_point_counts.items(), key=lambda x: x[1], reverse=True)

        print("Common praise points in positive reviews:")
        for praise_point, count in sorted_praise_points:
            pct = (count / len(positive_reviews)) * 100 if len(positive_reviews) > 0 else 0
            print(f"  {praise_point.replace('_', ' ').title()}: {count} mentions ({pct:.1f}%)")

        return sorted_praise_points

class SentimentVisualizer:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def plot_sentiment_distribution(self) -> None:
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Pie chart
        sentiment_counts = self.df['vader_sentiment'].value_counts()
        colors = {'positive': '#2ecc71', 'neutral': '#95a5a6', 'negative': '#e74c3c'}
        colors_list = [colors.get(x, '#95a5a6') for x in sentiment_counts.index]

        axes[0].pie(sentiment_counts.values, labels=sentiment_counts.index,
                    autopct='%1.1f%%', startangle=90, colors=colors_list)
        axes[0].set_title('Sentiment Distribution (VADER)', fontsize=14, fontweight='bold')

        # Bar chart by source
        sentiment_by_source = pd.crosstab(self.df['source'], self.df['vader_sentiment'])
        sentiment_by_source.plot(kind='bar', ax=axes[1], color=[colors.get(x, '#95a5a6')
                                                                 for x in sentiment_by_source.columns])
        axes[1].set_title('Sentiment by Source', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Source')
        axes[1].set_ylabel('Count')
        axes[1].legend(title='Sentiment')
        axes[1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'sentiment_distribution.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Sentiment distribution saved to: {VIZ_DIR / 'sentiment_distribution.png'}")
        plt.close()

    def create_wordclouds(self, analyzer: SentimentAnalyzer) -> None:
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Positive word cloud
        positive_text = ' '.join(self.df[self.df['vader_sentiment'] == 'positive']['cleaned_text'].dropna())
        if positive_text:
            wordcloud_pos = WordCloud(width=800, height=400, background_color='white',
                                      colormap='Greens').generate(positive_text)
            axes[0].imshow(wordcloud_pos, interpolation='bilinear')
            axes[0].axis('off')
            axes[0].set_title('Positive Reviews - Word Cloud', fontsize=14, fontweight='bold')

        # Negative word cloud
        negative_text = ' '.join(self.df[self.df['vader_sentiment'] == 'negative']['cleaned_text'].dropna())
        if negative_text:
            wordcloud_neg = WordCloud(width=800, height=400, background_color='white',
                                      colormap='Reds').generate(negative_text)
            axes[1].imshow(wordcloud_neg, interpolation='bilinear')
            axes[1].axis('off')
            axes[1].set_title('Negative Reviews - Word Cloud', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'wordclouds.png', dpi=300, bbox_inches='tight')
        print(f"✓ Word clouds saved to: {VIZ_DIR / 'wordclouds.png'}")
        plt.close()

    def plot_sentiment_scores(self) -> None:
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # VADER compound scores
        self.df['vader_compound'].hist(bins=30, ax=axes[0, 0], color='skyblue', edgecolor='black')
        axes[0, 0].set_title('VADER Compound Score Distribution', fontweight='bold')
        axes[0, 0].set_xlabel('Compound Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(x=0, color='red', linestyle='--', alpha=0.7, label='Neutral threshold')
        axes[0, 0].legend()

        # TextBlob polarity
        self.df['textblob_polarity'].hist(bins=30, ax=axes[0, 1], color='lightcoral', edgecolor='black')
        axes[0, 1].set_title('TextBlob Polarity Distribution', fontweight='bold')
        axes[0, 1].set_xlabel('Polarity')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(x=0, color='red', linestyle='--', alpha=0.7, label='Neutral threshold')
        axes[0, 1].legend()

        # Sentiment over time (if date available)
        if 'date' in self.df.columns or 'created_utc' in self.df.columns:
            date_col = 'date' if 'date' in self.df.columns else 'created_utc'
            self.df[date_col] = pd.to_datetime(self.df[date_col], errors='coerce')

            # Group by month and sentiment
            monthly_sentiment = self.df.groupby([pd.Grouper(key=date_col, freq='M'),
                                                  'vader_sentiment']).size().unstack(fill_value=0)

            if not monthly_sentiment.empty:
                monthly_sentiment.plot(kind='area', stacked=True, ax=axes[1, 0],
                                       color=['#2ecc71', '#e74c3c', '#95a5a6'])
                axes[1, 0].set_title('Sentiment Trend Over Time', fontweight='bold')
                axes[1, 0].set_xlabel('Date')
                axes[1, 0].set_ylabel('Number of Reviews')
                axes[1, 0].legend(title='Sentiment')

        # Sentiment score by source
        self.df.boxplot(column='vader_compound', by='source', ax=axes[1, 1])
        axes[1, 1].set_title('Sentiment Score by Source', fontweight='bold')
        axes[1, 1].set_xlabel('Source')
        axes[1, 1].set_ylabel('VADER Compound Score')
        plt.suptitle('')  # Remove default title

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'sentiment_scores.png', dpi=300, bbox_inches='tight')
        print(f"✓ Sentiment scores visualization saved to: {VIZ_DIR / 'sentiment_scores.png'}")
        plt.close()

def load_scraped_data() -> pd.DataFrame:
    
    all_reviews_file = DATA_SCRAPED_DIR / "all_reviews.csv"

    if all_reviews_file.exists():
        df = pd.read_csv(all_reviews_file)
        print(f"✓ Loaded {len(df)} reviews from: {all_reviews_file}")
        return df
    else:
        print(f"Warning: {all_reviews_file} not found")
        print("Attempting to load individual files...")

        # Try to load individual files
        dfs = []
        for file in DATA_SCRAPED_DIR.glob("*.csv"):
            if file.name != "all_reviews.csv":
                temp_df = pd.read_csv(file)
                dfs.append(temp_df)
                print(f"  ✓ Loaded {len(temp_df)} reviews from {file.name}")

        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            print(f"\n✓ Combined total: {len(df)} reviews")
            return df
        else:
            print("\n✗ No scraped data found. Please run web_scraper.py first")
            sys.exit(1)

def save_sentiment_results(df: pd.DataFrame) -> None:
    
    output_file = DATA_SCRAPED_DIR / "reviews_with_sentiment.csv"
    df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"\n✓ Sentiment analysis results saved to: {output_file}")

def main():
    
    print("\n" + "="*70)
    print("MINT MOBILE REVIEWS - SENTIMENT ANALYSIS")
    print("="*70 + "\n")

    # Load scraped data
    df = load_scraped_data()

    # Perform sentiment analysis
    analyzer = SentimentAnalyzer(df)
    df_with_sentiment = analyzer.analyze_all_reviews()

    # Extract insights
    analyzer.identify_pain_points()
    analyzer.identify_praise_points()

    # Create visualizations
    visualizer = SentimentVisualizer(df_with_sentiment)
    visualizer.plot_sentiment_distribution()
    visualizer.create_wordclouds(analyzer)
    visualizer.plot_sentiment_scores()

    # Save results
    save_sentiment_results(df_with_sentiment)

    print("\n" + "="*70)
    print("SENTIMENT ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nTotal reviews analyzed: {len(df_with_sentiment)}")
    print(f"Visualizations saved to: {VIZ_DIR}")
    print("\nKey Insights:")
    print("  - Use pain points to inform churn drivers")
    print("  - Use praise points to strengthen retention strategies")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
