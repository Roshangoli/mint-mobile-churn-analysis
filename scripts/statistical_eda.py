# Statistical analysis for churn dataset

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import shapiro, chi2_contingency, levene
from statsmodels.stats.outliers_influence import variance_inflation_factor
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Configuration
DATA_PROCESSED_DIR = project_root / "data" / "processed"
VIZ_DIR = project_root / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

class DistributionAnalyzer:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.results = {}

    def test_normality(self, column: str, alpha: float = 0.05) -> Dict:
        
        data = self.df[column].dropna()

        # Shapiro-Wilk test (works best for sample size < 5000)
        if len(data) <= 5000:
            statistic, p_value = shapiro(data)
            test_name = "Shapiro-Wilk"
        else:
            # For larger samples, use Kolmogorov-Smirnov test
            statistic, p_value = stats.kstest(data, 'norm')
            test_name = "Kolmogorov-Smirnov"

        # Calculate skewness and kurtosis
        skewness = stats.skew(data)
        kurtosis_val = stats.kurtosis(data)

        result = {
            'column': column,
            'test': test_name,
            'statistic': statistic,
            'p_value': p_value,
            'is_normal': p_value > alpha,
            'skewness': skewness,
            'kurtosis': kurtosis_val,
            'interpretation': self._interpret_normality(p_value, skewness, kurtosis_val, alpha)
        }

        return result

    def _interpret_normality(self, p_value: float, skewness: float,
                             kurtosis: float, alpha: float) -> str:
        
        interpretation = []

        if p_value > alpha:
            interpretation.append("✓ Distribution is approximately normal")
        else:
            interpretation.append("✗ Distribution is NOT normal")

        if abs(skewness) < 0.5:
            interpretation.append("fairly symmetrical")
        elif skewness > 0.5:
            interpretation.append(f"right-skewed (skewness={skewness:.2f})")
        else:
            interpretation.append(f"left-skewed (skewness={skewness:.2f})")

        if abs(kurtosis) < 0.5:
            interpretation.append("normal tail")
        elif kurtosis > 0.5:
            interpretation.append(f"heavy-tailed (kurtosis={kurtosis:.2f})")
        else:
            interpretation.append(f"light-tailed (kurtosis={kurtosis:.2f})")

        return " | ".join(interpretation)

    def analyze_all_distributions(self, numerical_cols: list) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("1. DISTRIBUTION ANALYSIS & NORMALITY TESTS")
        print("="*70 + "\n")

        results = []
        for col in numerical_cols:
            result = self.test_normality(col)
            results.append(result)

            print(f"\n{col}:")
            print(f"  Test: {result['test']}")
            print(f"  Statistic: {result['statistic']:.4f}")
            print(f"  P-value: {result['p_value']:.4f}")
            print(f"  Skewness: {result['skewness']:.4f}")
            print(f"  Kurtosis: {result['kurtosis']:.4f}")
            print(f"  {result['interpretation']}")

        results_df = pd.DataFrame(results)
        self.results['normality_tests'] = results_df

        return results_df

    def create_qq_plots(self, numerical_cols: list) -> None:
        
        n_cols = len(numerical_cols)
        n_rows = (n_cols + 2) // 3

        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]

        for idx, col in enumerate(numerical_cols):
            data = self.df[col].dropna()
            stats.probplot(data, dist="norm", plot=axes[idx])
            axes[idx].set_title(f'Q-Q Plot: {col}')
            axes[idx].grid(True, alpha=0.3)

        # Hide unused subplots
        for idx in range(len(numerical_cols), len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'qq_plots.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Q-Q plots saved to: {VIZ_DIR / 'qq_plots.png'}")
        plt.close()

    def create_distribution_plots(self, numerical_cols: list) -> None:
        
        n_cols = len(numerical_cols)
        n_rows = (n_cols + 2) // 3

        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]

        for idx, col in enumerate(numerical_cols):
            data = self.df[col].dropna()

            # Histogram + KDE
            axes[idx].hist(data, bins=30, density=True, alpha=0.6, color='skyblue', edgecolor='black')

            # Add KDE
            from scipy.stats import gaussian_kde
            kde = gaussian_kde(data)
            x_range = np.linspace(data.min(), data.max(), 100)
            axes[idx].plot(x_range, kde(x_range), 'r-', linewidth=2, label='KDE')

            # Add normal distribution overlay
            mu, sigma = data.mean(), data.std()
            normal_curve = stats.norm.pdf(x_range, mu, sigma)
            axes[idx].plot(x_range, normal_curve, 'g--', linewidth=2, label='Normal')

            axes[idx].set_title(f'{col}\n(μ={mu:.2f}, σ={sigma:.2f})')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Density')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)

        # Hide unused subplots
        for idx in range(len(numerical_cols), len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'distribution_plots.png', dpi=300, bbox_inches='tight')
        print(f"✓ Distribution plots saved to: {VIZ_DIR / 'distribution_plots.png'}")
        plt.close()

class OutlierDetector:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.results = {}

    def detect_outliers_iqr(self, column: str) -> Dict:
        
        data = self.df[column].dropna()
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = data[(data < lower_bound) | (data > upper_bound)]

        return {
            'column': column,
            'Q1': Q1,
            'Q3': Q3,
            'IQR': IQR,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'n_outliers': len(outliers),
            'outlier_pct': (len(outliers) / len(data)) * 100
        }

    def detect_outliers_zscore(self, column: str, threshold: float = 3) -> Dict:
        
        data = self.df[column].dropna()
        z_scores = np.abs(stats.zscore(data))
        outliers = data[z_scores > threshold]

        return {
            'column': column,
            'threshold': threshold,
            'n_outliers': len(outliers),
            'outlier_pct': (len(outliers) / len(data)) * 100,
            'max_zscore': z_scores.max()
        }

    def analyze_all_outliers(self, numerical_cols: list) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("2. OUTLIER DETECTION")
        print("="*70)

        results_iqr = []
        results_zscore = []

        for col in numerical_cols:
            iqr_result = self.detect_outliers_iqr(col)
            zscore_result = self.detect_outliers_zscore(col)

            results_iqr.append(iqr_result)
            results_zscore.append(zscore_result)

            print(f"\n{col}:")
            print(f"  IQR Method:")
            print(f"    Range: [{iqr_result['lower_bound']:.2f}, {iqr_result['upper_bound']:.2f}]")
            print(f"    Outliers: {iqr_result['n_outliers']} ({iqr_result['outlier_pct']:.2f}%)")
            print(f"  Z-score Method (threshold=3):")
            print(f"    Outliers: {zscore_result['n_outliers']} ({zscore_result['outlier_pct']:.2f}%)")

        results_df = pd.DataFrame(results_iqr)
        self.results['outliers_iqr'] = results_df
        self.results['outliers_zscore'] = pd.DataFrame(results_zscore)

        print("\n✓ Outlier detection complete")
        print("  Recommendation: Keep outliers for business analysis (represent high-value customers)")

        return results_df

    def create_boxplots(self, numerical_cols: list) -> None:
        
        n_cols = len(numerical_cols)
        n_rows = (n_cols + 2) // 3

        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]

        for idx, col in enumerate(numerical_cols):
            data = self.df[col].dropna()
            axes[idx].boxplot(data, vert=True)
            axes[idx].set_title(f'Box Plot: {col}')
            axes[idx].set_ylabel(col)
            axes[idx].grid(True, alpha=0.3)

        # Hide unused subplots
        for idx in range(len(numerical_cols), len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'boxplots.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Box plots saved to: {VIZ_DIR / 'boxplots.png'}")
        plt.close()

class VarianceAnalyzer:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.results = {}

    def analyze_variance(self, numerical_cols: list) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("3. VARIANCE ANALYSIS")
        print("="*70 + "\n")

        results = []
        for col in numerical_cols:
            data = self.df[col].dropna()

            result = {
                'column': col,
                'mean': data.mean(),
                'variance': data.var(),
                'std_dev': data.std(),
                'coef_variation': (data.std() / data.mean()) * 100 if data.mean() != 0 else 0,
                'range': data.max() - data.min()
            }
            results.append(result)

            print(f"{col}:")
            print(f"  Mean: {result['mean']:.2f}")
            print(f"  Variance: {result['variance']:.2f}")
            print(f"  Std Dev: {result['std_dev']:.2f}")
            print(f"  Coefficient of Variation: {result['coef_variation']:.2f}%")
            print(f"  Range: {result['range']:.2f}\n")

        results_df = pd.DataFrame(results)
        self.results['variance_stats'] = results_df

        return results_df

    def compare_variance_by_churn(self, numerical_cols: list, target_col: str = 'ChurnLabel') -> None:
        
        print("\n" + "="*70)
        print("4. VARIANCE COMPARISON: CHURNED vs RETAINED")
        print("="*70 + "\n")

        if target_col not in self.df.columns:
            print(f"Warning: {target_col} not found in dataset")
            return

        results = []
        for col in numerical_cols:
            churned = self.df[self.df[target_col] == 1][col].dropna()
            retained = self.df[self.df[target_col] == 0][col].dropna()

            # Levene's test for equal variances
            statistic, p_value = levene(churned, retained)

            result = {
                'column': col,
                'variance_churned': churned.var(),
                'variance_retained': retained.var(),
                'std_churned': churned.std(),
                'std_retained': retained.std(),
                'levene_statistic': statistic,
                'levene_p_value': p_value,
                'equal_variance': p_value > 0.05
            }
            results.append(result)

            print(f"{col}:")
            print(f"  Churned - Variance: {result['variance_churned']:.2f}, Std: {result['std_churned']:.2f}")
            print(f"  Retained - Variance: {result['variance_retained']:.2f}, Std: {result['std_retained']:.2f}")
            print(f"  Levene's Test: statistic={statistic:.4f}, p-value={p_value:.4f}")
            print(f"  Equal variances: {'Yes' if result['equal_variance'] else 'No'}\n")

        self.results['variance_comparison'] = pd.DataFrame(results)

class HypothesisTester:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.results = {}

    def perform_ttest(self, column: str, target_col: str = 'ChurnLabel', alpha: float = 0.05) -> Dict:
        
        churned = self.df[self.df[target_col] == 1][column].dropna()
        retained = self.df[self.df[target_col] == 0][column].dropna()

        # Independent t-test
        t_statistic, p_value = stats.ttest_ind(churned, retained)

        # Calculate effect size (Cohen's d)
        mean_diff = churned.mean() - retained.mean()
        pooled_std = np.sqrt(((len(churned)-1)*churned.var() + (len(retained)-1)*retained.var()) /
                              (len(churned) + len(retained) - 2))
        cohens_d = mean_diff / pooled_std if pooled_std != 0 else 0

        result = {
            'feature': column,
            'mean_churned': churned.mean(),
            'mean_retained': retained.mean(),
            'mean_difference': mean_diff,
            't_statistic': t_statistic,
            'p_value': p_value,
            'significant': p_value < alpha,
            'cohens_d': cohens_d,
            'effect_size': self._interpret_effect_size(cohens_d)
        }

        return result

    def _interpret_effect_size(self, cohens_d: float) -> str:
        
        abs_d = abs(cohens_d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"

    def perform_chi_square(self, column: str, target_col: str = 'ChurnLabel', alpha: float = 0.05) -> Dict:
        
        contingency_table = pd.crosstab(self.df[column], self.df[target_col])
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)

        # Calculate Cramér's V for effect size
        n = contingency_table.sum().sum()
        min_dim = min(contingency_table.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0

        result = {
            'feature': column,
            'chi2_statistic': chi2,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'significant': p_value < alpha,
            'cramers_v': cramers_v,
            'association_strength': self._interpret_cramers_v(cramers_v)
        }

        return result

    def _interpret_cramers_v(self, cramers_v: float) -> str:
        
        if cramers_v < 0.1:
            return "negligible"
        elif cramers_v < 0.3:
            return "weak"
        elif cramers_v < 0.5:
            return "moderate"
        else:
            return "strong"

    def analyze_all_hypotheses(self, numerical_cols: list, categorical_cols: list) -> None:
        
        print("\n" + "="*70)
        print("5. HYPOTHESIS TESTING")
        print("="*70)

        # T-tests for numerical features
        print("\n" + "-"*70)
        print("T-TESTS: Numerical Features")
        print("-"*70 + "\n")

        ttest_results = []
        for col in numerical_cols:
            result = self.perform_ttest(col)
            ttest_results.append(result)

            print(f"{col}:")
            print(f"  Mean (Churned): {result['mean_churned']:.2f}")
            print(f"  Mean (Retained): {result['mean_retained']:.2f}")
            print(f"  Difference: {result['mean_difference']:.2f}")
            print(f"  t-statistic: {result['t_statistic']:.4f}")
            print(f"  p-value: {result['p_value']:.4f}")
            print(f"  Significant: {'✓ Yes' if result['significant'] else '✗ No'}")
            print(f"  Effect size (Cohen's d): {result['cohens_d']:.4f} ({result['effect_size']})\n")

        self.results['ttest_results'] = pd.DataFrame(ttest_results)

        # Chi-square tests for categorical features
        print("\n" + "-"*70)
        print("CHI-SQUARE TESTS: Categorical Features")
        print("-"*70 + "\n")

        chi2_results = []
        for col in categorical_cols:
            if col != 'ChurnLabel' and col != 'Churn':  # Skip target variable
                result = self.perform_chi_square(col)
                chi2_results.append(result)

                print(f"{col}:")
                print(f"  χ² statistic: {result['chi2_statistic']:.4f}")
                print(f"  p-value: {result['p_value']:.4f}")
                print(f"  Degrees of freedom: {result['degrees_of_freedom']}")
                print(f"  Significant: {'✓ Yes' if result['significant'] else '✗ No'}")
                print(f"  Association strength (Cramér's V): {result['cramers_v']:.4f} ({result['association_strength']})\n")

        self.results['chi2_results'] = pd.DataFrame(chi2_results)

class CorrelationAnalyzer:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.results = {}

    def calculate_correlations(self, numerical_cols: list) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("6. CORRELATION ANALYSIS")
        print("="*70 + "\n")

        # Pearson correlation
        pearson_corr = self.df[numerical_cols].corr(method='pearson')
        print("✓ Pearson correlation matrix calculated")

        # Spearman correlation (for non-linear relationships)
        spearman_corr = self.df[numerical_cols].corr(method='spearman')
        print("✓ Spearman correlation matrix calculated")

        self.results['pearson_corr'] = pearson_corr
        self.results['spearman_corr'] = spearman_corr

        return pearson_corr

    def calculate_vif(self, numerical_cols: list) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("7. MULTICOLLINEARITY CHECK (VIF)")
        print("="*70 + "\n")

        # Prepare data
        X = self.df[numerical_cols].dropna()

        vif_data = []
        for i, col in enumerate(numerical_cols):
            vif = variance_inflation_factor(X.values, i)
            vif_data.append({
                'feature': col,
                'VIF': vif,
                'multicollinearity': 'High (>10)' if vif > 10 else 'Moderate (5-10)' if vif > 5 else 'Low (<5)'
            })

        vif_df = pd.DataFrame(vif_data).sort_values('VIF', ascending=False)

        print(vif_df.to_string(index=False))
        print("\n✓ VIF analysis complete")
        print("  Note: VIF > 10 indicates high multicollinearity")

        self.results['vif'] = vif_df
        return vif_df

    def create_correlation_heatmap(self, numerical_cols: list) -> None:
        
        pearson_corr = self.df[numerical_cols].corr(method='pearson')

        plt.figure(figsize=(12, 10))
        sns.heatmap(pearson_corr, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Pearson Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Correlation heatmap saved to: {VIZ_DIR / 'correlation_heatmap.png'}")
        plt.close()

class PercentileAnalyzer:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.results = {}

    def calculate_percentiles(self, numerical_cols: list) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("8. PERCENTILE & RANGE ANALYSIS")
        print("="*70 + "\n")

        percentiles = [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        results = []

        for col in numerical_cols:
            data = self.df[col].dropna()

            result = {
                'feature': col,
                'min': data.min(),
                'p25': data.quantile(0.25),
                'p50': data.quantile(0.50),
                'p75': data.quantile(0.75),
                'p90': data.quantile(0.90),
                'p95': data.quantile(0.95),
                'p99': data.quantile(0.99),
                'max': data.max(),
                'range': data.max() - data.min(),
                'IQR': data.quantile(0.75) - data.quantile(0.25)
            }
            results.append(result)

        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))

        self.results['percentiles'] = results_df
        return results_df

def load_processed_data() -> pd.DataFrame:
    
    data_file = DATA_PROCESSED_DIR / "telco_churn_cleaned.csv"

    if not data_file.exists():
        print(f"Error: Processed data not found at {data_file}")
        print("Please run data_cleaning.py first")
        sys.exit(1)

    df = pd.read_csv(data_file)
    print(f"✓ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")

    return df

def main():
    
    print("\n" + "="*70)
    print("COMPREHENSIVE STATISTICAL EDA")
    print("="*70 + "\n")

    # Load data
    df = load_processed_data()

    # Identify numerical and categorical columns
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_cols = [col for col in df.select_dtypes(include=['object']).columns
                        if col not in ['customerID', 'Churn']]

    # 1. Distribution Analysis
    dist_analyzer = DistributionAnalyzer(df)
    dist_analyzer.analyze_all_distributions(numerical_cols)
    dist_analyzer.create_distribution_plots(numerical_cols)
    dist_analyzer.create_qq_plots(numerical_cols)

    # 2. Outlier Detection
    outlier_detector = OutlierDetector(df)
    outlier_detector.analyze_all_outliers(numerical_cols)
    outlier_detector.create_boxplots(numerical_cols)

    # 3. Variance Analysis
    var_analyzer = VarianceAnalyzer(df)
    var_analyzer.analyze_variance(numerical_cols)
    var_analyzer.compare_variance_by_churn(numerical_cols)

    # 4. Hypothesis Testing
    hyp_tester = HypothesisTester(df)
    hyp_tester.analyze_all_hypotheses(numerical_cols, categorical_cols)

    # 5. Correlation Analysis
    corr_analyzer = CorrelationAnalyzer(df)
    corr_analyzer.calculate_correlations(numerical_cols)
    corr_analyzer.calculate_vif(numerical_cols)
    corr_analyzer.create_correlation_heatmap(numerical_cols)

    # 6. Percentile Analysis
    perc_analyzer = PercentileAnalyzer(df)
    perc_analyzer.calculate_percentiles(numerical_cols)

    print("\n" + "="*70)
    print("STATISTICAL EDA COMPLETE")
    print("="*70)
    print(f"\nAll visualizations saved to: {VIZ_DIR}")
    print("\nNext step: Proceed with churn analysis and modeling")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
