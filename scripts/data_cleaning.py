# Data cleaning and quality checks

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Configuration
DATA_RAW_DIR = project_root / "data" / "raw"
DATA_PROCESSED_DIR = project_root / "data" / "processed"
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

class DataQualityChecker:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.report = {}

    def check_missing_values(self) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("1. MISSING VALUE ANALYSIS")
        print("="*70)

        missing_stats = pd.DataFrame({
            'Column': self.df.columns,
            'Missing_Count': self.df.isnull().sum().values,
            'Missing_Percentage': (self.df.isnull().sum().values / len(self.df) * 100).round(2)
        })

        missing_stats = missing_stats[missing_stats['Missing_Count'] > 0].sort_values(
            'Missing_Percentage', ascending=False
        )

        if len(missing_stats) > 0:
            print(f"\nFound {len(missing_stats)} columns with missing values:")
            print(missing_stats.to_string(index=False))
        else:
            print("\n✓ No missing values found")

        self.report['missing_values'] = missing_stats
        return missing_stats

    def check_duplicates(self) -> int:
        
        print("\n" + "="*70)
        print("2. DUPLICATE DETECTION")
        print("="*70)

        duplicates = self.df.duplicated().sum()
        duplicate_pct = (duplicates / len(self.df) * 100)

        print(f"\nTotal duplicate rows: {duplicates} ({duplicate_pct:.2f}%)")

        if duplicates > 0:
            print(f"Action: Duplicate rows will be removed")
            self.df = self.df.drop_duplicates()
            print(f"✓ Removed {duplicates} duplicate rows")
            print(f"New dataset shape: {self.df.shape}")

        self.report['duplicates'] = duplicates
        return duplicates

    def check_data_types(self) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("3. DATA TYPE ANALYSIS")
        print("="*70)

        dtypes_df = pd.DataFrame({
            'Column': self.df.columns,
            'Data_Type': self.df.dtypes.values,
            'Unique_Values': [self.df[col].nunique() for col in self.df.columns],
            'Sample_Value': [self.df[col].iloc[0] if len(self.df) > 0 else None for col in self.df.columns]
        })

        print("\n" + dtypes_df.to_string(index=False))

        self.report['data_types'] = dtypes_df
        return dtypes_df

    def check_data_consistency(self) -> Dict:
        
        print("\n" + "="*70)
        print("4. DATA CONSISTENCY VALIDATION")
        print("="*70)

        consistency_issues = {}

        # Check if required columns exist
        if all(col in self.df.columns for col in ['tenure', 'MonthlyCharges', 'TotalCharges']):
            # Convert TotalCharges to numeric (might be object type with spaces)
            self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce')

            # Calculate expected total charges
            expected_total = self.df['MonthlyCharges'] * self.df['tenure']

            # Calculate difference
            difference = np.abs(self.df['TotalCharges'] - expected_total)

            # Flag records with significant inconsistency (>10% difference)
            inconsistent_mask = (difference / self.df['TotalCharges']) > 0.10
            inconsistent_count = inconsistent_mask.sum()

            print(f"\nChecking: TotalCharges ≈ MonthlyCharges × tenure")
            print(f"Inconsistent records: {inconsistent_count} ({inconsistent_count/len(self.df)*100:.2f}%)")

            if inconsistent_count > 0:
                print(f"\nSample of inconsistent records:")
                sample = self.df[inconsistent_mask][['tenure', 'MonthlyCharges', 'TotalCharges']].head()
                print(sample.to_string())

            consistency_issues['total_charges_inconsistency'] = inconsistent_count

        else:
            print("\n⚠ Required columns not found for consistency check")

        self.report['consistency'] = consistency_issues
        return consistency_issues

    def check_value_ranges(self) -> Dict:
        
        print("\n" + "="*70)
        print("5. VALUE RANGE VALIDATION")
        print("="*70)

        range_issues = {}

        # Get numerical columns
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns

        print("\nNumerical columns value ranges:")
        for col in numerical_cols:
            min_val = self.df[col].min()
            max_val = self.df[col].max()
            print(f"\n{col}:")
            print(f"  Range: [{min_val:.2f}, {max_val:.2f}]")

            # Check for negative values where they shouldn't exist
            if col in ['tenure', 'MonthlyCharges', 'TotalCharges']:
                negative_count = (self.df[col] < 0).sum()
                if negative_count > 0:
                    print(f"  ⚠ WARNING: {negative_count} negative values found (invalid)")
                    range_issues[col] = f"{negative_count} negative values"

        self.report['range_validation'] = range_issues
        return range_issues

    def generate_summary_report(self) -> None:
        
        print("\n" + "="*70)
        print("DATA QUALITY SUMMARY REPORT")
        print("="*70)

        print(f"\nDataset Shape: {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")
        print(f"\nMemory Usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

        if self.report:
            print("\nKey Findings:")
            if 'duplicates' in self.report:
                print(f"  - Duplicate rows: {self.report['duplicates']}")
            if 'missing_values' in self.report and len(self.report['missing_values']) > 0:
                print(f"  - Columns with missing values: {len(self.report['missing_values'])}")
            if 'consistency' in self.report:
                for key, value in self.report['consistency'].items():
                    print(f"  - {key}: {value}")

        print("\n" + "="*70)

    def get_cleaned_data(self) -> pd.DataFrame:
        
        return self.df

class DataCleaner:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def handle_missing_values(self) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("HANDLING MISSING VALUES")
        print("="*70)

        # Convert TotalCharges to numeric (might contain spaces)
        if 'TotalCharges' in self.df.columns:
            self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce')

            # For customers with 0 tenure, TotalCharges should be 0
            missing_total_charges = self.df['TotalCharges'].isnull()
            print(f"\nMissing TotalCharges: {missing_total_charges.sum()}")

            if missing_total_charges.sum() > 0:
                # Check if these are new customers (tenure = 0)
                new_customers = self.df[missing_total_charges & (self.df['tenure'] == 0)]
                print(f"  - New customers (tenure=0): {len(new_customers)}")

                # Fill missing TotalCharges with 0 for new customers
                self.df.loc[missing_total_charges & (self.df['tenure'] == 0), 'TotalCharges'] = 0

                # For others, impute with MonthlyCharges * tenure
                self.df.loc[missing_total_charges & (self.df['tenure'] > 0), 'TotalCharges'] = \
                    self.df.loc[missing_total_charges & (self.df['tenure'] > 0), 'MonthlyCharges'] * \
                    self.df.loc[missing_total_charges & (self.df['tenure'] > 0), 'tenure']

                print(f"✓ Imputed missing TotalCharges")

        return self.df

    def create_derived_features(self) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("FEATURE ENGINEERING")
        print("="*70)

        # 1. Average monthly spend (total / tenure)
        self.df['AvgMonthlySpend'] = self.df['TotalCharges'] / self.df['tenure'].replace(0, 1)

        # 2. Tenure groups
        self.df['TenureGroup'] = pd.cut(
            self.df['tenure'],
            bins=[0, 12, 24, 48, 72],
            labels=['0-12 months', '12-24 months', '24-48 months', '48+ months']
        )

        # 3. Contract value segment
        self.df['ValueSegment'] = pd.cut(
            self.df['MonthlyCharges'],
            bins=[0, 30, 60, 90, 150],
            labels=['Low', 'Medium', 'High', 'Premium']
        )

        # 4. Total number of services
        service_cols = ['PhoneService', 'InternetService', 'OnlineSecurity',
                        'OnlineBackup', 'DeviceProtection', 'TechSupport',
                        'StreamingTV', 'StreamingMovies']

        # Count services (assuming 'Yes' means service is active)
        if all(col in self.df.columns for col in service_cols):
            self.df['TotalServices'] = sum([self.df[col].apply(lambda x: 1 if x == 'Yes' else 0)
                                            for col in service_cols])

        # 5. Has multiple lines
        if 'MultipleLines' in self.df.columns:
            self.df['HasMultipleLines'] = (self.df['MultipleLines'] == 'Yes').astype(int)

        # 6. Has internet service
        if 'InternetService' in self.df.columns:
            self.df['HasInternet'] = (self.df['InternetService'] != 'No').astype(int)

        # 7. Is senior citizen (already exists, just make it clearer)
        if 'SeniorCitizen' in self.df.columns:
            self.df['IsSenior'] = self.df['SeniorCitizen']

        # 8. Customer lifetime value (CLV) proxy
        self.df['CLV_Proxy'] = self.df['TotalCharges']

        print("\n✓ Created derived features:")
        print("  - AvgMonthlySpend")
        print("  - TenureGroup")
        print("  - ValueSegment")
        print("  - TotalServices")
        print("  - HasMultipleLines")
        print("  - HasInternet")
        print("  - CLV_Proxy")

        return self.df

    def encode_target_variable(self) -> pd.DataFrame:
        
        if 'Churn' in self.df.columns:
            # Convert to binary
            self.df['ChurnLabel'] = self.df['Churn'].map({'Yes': 1, 'No': 0})
            print("\n✓ Encoded target variable: ChurnLabel (1=Churned, 0=Retained)")

        return self.df

    def get_cleaned_data(self) -> pd.DataFrame:
        
        return self.df

def load_raw_data() -> pd.DataFrame:
    
    raw_file = DATA_RAW_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

    if not raw_file.exists():
        print(f"Error: Raw data file not found at {raw_file}")
        print("Please run data_acquisition.py first to download the dataset")
        sys.exit(1)

    print(f"Loading data from: {raw_file}")
    df = pd.read_csv(raw_file)
    print(f"✓ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")

    return df

def save_processed_data(df: pd.DataFrame, filename: str = "telco_churn_cleaned.csv") -> None:
    
    output_path = DATA_PROCESSED_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"\n✓ Saved processed data to: {output_path}")
    print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

def main():
    
    print("\n" + "="*70)
    print("TELECOM CHURN DATA - CLEANING & QUALITY CHECKS")
    print("="*70 + "\n")

    # Load raw data
    df = load_raw_data()

    # Run quality checks
    print("\n" + "="*70)
    print("STEP 1: DATA QUALITY CHECKS")
    print("="*70)

    qc = DataQualityChecker(df)
    qc.check_missing_values()
    qc.check_duplicates()
    qc.check_data_types()
    qc.check_data_consistency()
    qc.check_value_ranges()
    qc.generate_summary_report()

    # Get data after quality checks
    df_checked = qc.get_cleaned_data()

    # Clean data
    print("\n" + "="*70)
    print("STEP 2: DATA CLEANING & PREPROCESSING")
    print("="*70)

    cleaner = DataCleaner(df_checked)
    df_cleaned = cleaner.handle_missing_values()
    df_cleaned = cleaner.create_derived_features()
    df_cleaned = cleaner.encode_target_variable()

    # Save processed data
    save_processed_data(df_cleaned)

    # Display final summary
    print("\n" + "="*70)
    print("DATA CLEANING COMPLETE")
    print("="*70)
    print(f"\nFinal dataset shape: {df_cleaned.shape[0]:,} rows × {df_cleaned.shape[1]} columns")
    print(f"\nNew features added: {df_cleaned.shape[1] - df.shape[1]}")
    print("\nNext step: Run statistical_eda.py for comprehensive statistical analysis")
    print("="*70 + "\n")

    return df_cleaned

if __name__ == "__main__":
    main()
