# Run complete churn analysis pipeline

import sys
from pathlib import Path
import subprocess
import time

project_root = Path(__file__).parent

SCRIPTS_DIR = project_root / "scripts"

def print_header(text):
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70 + "\n")

def run_script(script_name, description):
    print_header(description)

    script_path = SCRIPTS_DIR / script_name

    if not script_path.exists():
        print(f"✗ Script not found: {script_path}")
        return False

    try:
        print(f"Running: {script_name}\n")
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=False,
            text=True
        )

        if result.returncode == 0:
            print(f"\n✓ {description} completed successfully")
            return True
        else:
            print(f"\n✗ {description} failed with return code {result.returncode}")
            return False

    except Exception as e:
        print(f"\n✗ Error running {script_name}: {e}")
        return False

def main():

    print_header("MINT MOBILE CHURN ANALYSIS - FULL PIPELINE")

    print("This script will run the complete analysis pipeline:")
    print("1. Data Acquisition")
    print("2. Web Scraping (optional)")
    print("3. Data Cleaning")
    print("4. Statistical EDA")
    print("5. Machine Learning Modeling")
    print("6. Sentiment Analysis")
    print("7. Executive Summary Generation")

    response = input("\nDo you want to proceed? (y/n): ")

    if response.lower() != 'y':
        print("\nAnalysis cancelled.")
        return

    # Ask about web scraping
    scrape_reviews = input("\nDo you want to scrape customer reviews? (requires API credentials) (y/n): ")
    include_scraping = scrape_reviews.lower() == 'y'

    start_time = time.time()

    # Step 1: Data Acquisition
    success = run_script("data_acquisition.py", "STEP 1: DATA ACQUISITION")
    if not success:
        print("\n⚠ Warning: Data acquisition failed. Make sure to download data manually.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return

    # Step 2: Web Scraping (optional)
    if include_scraping:
        run_script("web_scraper.py", "STEP 2: WEB SCRAPING")
    else:
        print_header("STEP 2: WEB SCRAPING (SKIPPED)")
        print("Skipping web scraping as requested.")

    # Step 3: Data Cleaning
    success = run_script("data_cleaning.py", "STEP 3: DATA CLEANING")
    if not success:
        print("\n✗ Data cleaning failed. Cannot proceed.")
        return

    # Step 4: Statistical EDA
    success = run_script("statistical_eda.py", "STEP 4: STATISTICAL EDA")
    if not success:
        print("\n⚠ Warning: Statistical EDA failed, but continuing...")

    # Step 5: Machine Learning Modeling
    success = run_script("churn_modeling.py", "STEP 5: MACHINE LEARNING MODELING")
    if not success:
        print("\n⚠ Warning: ML modeling failed, but continuing...")

    # Step 6: Sentiment Analysis (if reviews were scraped)
    if include_scraping:
        run_script("sentiment_analysis.py", "STEP 6: SENTIMENT ANALYSIS")
    else:
        print_header("STEP 6: SENTIMENT ANALYSIS (SKIPPED)")
        print("Skipping sentiment analysis (no reviews to analyze).")

    # Step 7: Executive Summary
    run_script("generate_executive_summary.py", "STEP 7: EXECUTIVE SUMMARY")

    # Calculate total time
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)

    # Final summary
    print_header("ANALYSIS PIPELINE COMPLETE")

    print(f"Total execution time: {minutes} minutes {seconds} seconds\n")

    print("📊 Output Locations:")
    print(f"  - Processed Data: {project_root / 'data' / 'processed'}")
    print(f"  - Visualizations: {project_root / 'visualizations'}")
    print(f"  - Models: {project_root / 'models'}")
    print(f"  - Reports: {project_root / 'reports'}")

    print("\n📓 Next Steps:")
    print("  1. Review the Jupyter notebook: notebooks/Mint_Mobile_Churn_Analysis.ipynb")
    print("  2. Examine visualizations in the visualizations/ folder")
    print("  3. Read the executive summary in reports/")
    print("  4. Customize retention strategies for your use case")

    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Unexpected error: {e}")
        sys.exit(1)
