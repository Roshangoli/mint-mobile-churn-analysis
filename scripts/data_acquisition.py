# Download churn dataset from Kaggle

import os
import sys
from pathlib import Path
import zipfile
import requests

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Configuration
DATA_RAW_DIR = project_root / "data" / "raw"
KAGGLE_DATASET = "blastchar/telco-customer-churn"  # IBM Telco Customer Churn dataset

def setup_kaggle_credentials():
    
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"

    if not kaggle_json.exists():
        print("\n" + "="*70)
        print("KAGGLE API CREDENTIALS NOT FOUND")
        print("="*70)
        print("\nTo download data from Kaggle, you need to set up API credentials:")
        print("\n1. Go to https://www.kaggle.com/account")
        print("2. Scroll down to 'API' section")
        print("3. Click 'Create New API Token' to download kaggle.json")
        print(f"4. Move kaggle.json to: {kaggle_dir}")
        print("\nOn Unix/Mac: chmod 600 ~/.kaggle/kaggle.json")
        print("="*70 + "\n")
        return False

    # Set proper permissions on Unix-based systems
    if os.name != 'nt':
        os.chmod(kaggle_json, 0o600)

    return True

def download_kaggle_dataset():
    
    if not setup_kaggle_credentials():
        return False

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        print(f"\nDownloading dataset: {KAGGLE_DATASET}")
        print(f"Destination: {DATA_RAW_DIR}\n")

        # Initialize Kaggle API
        api = KaggleApi()
        api.authenticate()

        # Create raw data directory if it doesn't exist
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

        # Download dataset
        api.dataset_download_files(
            KAGGLE_DATASET,
            path=DATA_RAW_DIR,
            unzip=True
        )

        print("\n✓ Dataset downloaded successfully!")
        print(f"\nFiles in {DATA_RAW_DIR}:")
        for file in DATA_RAW_DIR.iterdir():
            print(f"  - {file.name}")

        return True

    except ImportError:
        print("Error: kaggle package not installed. Run: pip install kaggle")
        return False
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False

def verify_dataset():
    
    expected_file = DATA_RAW_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

    if expected_file.exists():
        import pandas as pd
        df = pd.read_csv(expected_file)
        print("\n" + "="*70)
        print("DATASET VERIFICATION")
        print("="*70)
        print(f"\nDataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        print(f"File size: {expected_file.stat().st_size / 1024 / 1024:.2f} MB")
        print(f"\nColumns: {', '.join(df.columns.tolist())}")
        print("\n✓ Dataset verified successfully!")
        print("="*70 + "\n")
        return True
    else:
        print(f"\n✗ Expected file not found: {expected_file}")
        return False

def download_alternative_datasets():
    
    print("\nAttempting to download from alternative source...")

    # This is a placeholder - you might need to find alternative sources
    # or manually download and place the file in data/raw/

    print("\nAlternative download options:")
    print("1. Manually download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
    print(f"2. Save the CSV file to: {DATA_RAW_DIR}")
    print("3. File should be named: WA_Fn-UseC_-Telco-Customer-Churn.csv")

def main():
    
    print("\n" + "="*70)
    print("MINT MOBILE CHURN ANALYSIS - DATA ACQUISITION")
    print("="*70 + "\n")

    # Download from Kaggle
    success = download_kaggle_dataset()

    if success:
        verify_dataset()
    else:
        download_alternative_datasets()

    print("\nNext steps:")
    print("1. Run web scrapers to collect Mint Mobile reviews")
    print("2. Run data_cleaning.py to prepare the dataset")
    print("3. Proceed with analysis in Jupyter notebook")
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    main()
