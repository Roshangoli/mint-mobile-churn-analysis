# ML pipeline for customer churn prediction

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

# ML libraries
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Configuration
DATA_PROCESSED_DIR = project_root / "data" / "processed"
MODELS_DIR = project_root / "models"
VIZ_DIR = project_root / "visualizations"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

class ChurnDataPreprocessor:
    

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.encoders = {}
        self.scaler = None
        self.feature_columns = None

    def encode_categorical_features(self) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("1. ENCODING CATEGORICAL FEATURES")
        print("="*70 + "\n")

        # Identify categorical columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()

        # Remove target and ID columns
        categorical_cols = [col for col in categorical_cols
                            if col not in ['Churn', 'customerID', 'TenureGroup']]

        print(f"Encoding {len(categorical_cols)} categorical features...")

        # Binary encoding for binary features
        binary_cols = []
        for col in categorical_cols:
            unique_vals = self.df[col].nunique()
            if unique_vals == 2:
                binary_cols.append(col)

        print(f"\nBinary encoding ({len(binary_cols)} features):")
        for col in binary_cols:
            le = LabelEncoder()
            self.df[col + '_encoded'] = le.fit_transform(self.df[col].astype(str))
            self.encoders[col] = le
            print(f"  - {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

        # Drop original binary columns after encoding
        self.df = self.df.drop(columns=binary_cols)

        # One-hot encoding for multi-category features
        multi_category_cols = [col for col in categorical_cols if col not in binary_cols]

        if multi_category_cols:
            print(f"\nOne-hot encoding ({len(multi_category_cols)} features):")
            for col in multi_category_cols:
                print(f"  - {col}")

            df_encoded = pd.get_dummies(self.df, columns=multi_category_cols, prefix=multi_category_cols)
            self.df = df_encoded

        print("\n✓ Categorical encoding complete")

        return self.df

    def scale_numerical_features(self, numerical_cols: List[str]) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("2. SCALING NUMERICAL FEATURES")
        print("="*70 + "\n")

        self.scaler = StandardScaler()

        # Create scaled versions of numerical columns
        for col in numerical_cols:
            if col in self.df.columns:
                self.df[col + '_scaled'] = self.scaler.fit_transform(self.df[[col]])
                print(f"✓ Scaled: {col}")

        print("\n✓ Feature scaling complete")

        return self.df

    def prepare_features_target(self, target_col: str = 'ChurnLabel') -> Tuple[pd.DataFrame, pd.Series]:
        
        print("\n" + "="*70)
        print("3. PREPARING FEATURE MATRIX")
        print("="*70 + "\n")

        # Drop unnecessary columns
        drop_cols = ['customerID', 'Churn', 'TenureGroup', 'ValueSegment', 'CustomerSegment']
        drop_cols = [col for col in drop_cols if col in self.df.columns]

        # Also drop any remaining object type columns (categorical that weren't encoded)
        object_cols = self.df.select_dtypes(include=['object']).columns.tolist()
        drop_cols.extend([col for col in object_cols if col not in drop_cols])

        # Prepare features
        X = self.df.drop(columns=drop_cols + [target_col])

        # Remove non-scaled versions if scaled versions exist
        cols_to_drop = []
        for col in X.columns:
            if col + '_scaled' in X.columns and not col.endswith('_scaled'):
                cols_to_drop.append(col)

        X = X.drop(columns=cols_to_drop)

        # Target variable
        y = self.df[target_col]

        print(f"Feature matrix shape: {X.shape}")
        print(f"Target distribution:")
        print(f"  - Retained (0): {(y == 0).sum()} ({(y == 0).sum()/len(y)*100:.2f}%)")
        print(f"  - Churned (1): {(y == 1).sum()} ({(y == 1).sum()/len(y)*100:.2f}%)")

        self.feature_columns = X.columns.tolist()

        return X, y

    def get_encoders(self) -> Dict:
        
        return {
            'encoders': self.encoders,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }

class ChurnModelBuilder:
    

    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.models = {}
        self.results = {}

    def handle_class_imbalance(self) -> Tuple:
        
        print("\n" + "="*70)
        print("HANDLING CLASS IMBALANCE")
        print("="*70 + "\n")

        print(f"Original training set:")
        print(f"  - Retained (0): {(self.y_train == 0).sum()}")
        print(f"  - Churned (1): {(self.y_train == 1).sum()}")

        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(self.X_train, self.y_train)

        print(f"\nBalanced training set:")
        print(f"  - Retained (0): {(y_train_balanced == 0).sum()}")
        print(f"  - Churned (1): {(y_train_balanced == 1).sum()}")
        print("\n✓ SMOTE applied successfully")

        return X_train_balanced, y_train_balanced

    def train_logistic_regression(self, X_train, y_train) -> None:
        
        print("\n" + "="*70)
        print("1. LOGISTIC REGRESSION (Baseline)")
        print("="*70 + "\n")

        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X_train, y_train)

        self.models['Logistic Regression'] = lr
        print("✓ Logistic Regression trained")

    def train_random_forest(self, X_train, y_train) -> None:
        
        print("\n" + "="*70)
        print("2. RANDOM FOREST CLASSIFIER")
        print("="*70 + "\n")

        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)

        self.models['Random Forest'] = rf
        print("✓ Random Forest trained")

    def train_gradient_boosting(self, X_train, y_train) -> None:
        
        print("\n" + "="*70)
        print("3. GRADIENT BOOSTING (XGBoost)")
        print("="*70 + "\n")

        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss'
        )
        xgb.fit(X_train, y_train)

        self.models['XGBoost'] = xgb
        print("✓ XGBoost trained")

    def train_lightgbm(self, X_train, y_train) -> None:
        
        print("\n" + "="*70)
        print("4. LIGHTGBM CLASSIFIER")
        print("="*70 + "\n")

        lgbm = LGBMClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            verbose=-1
        )
        lgbm.fit(X_train, y_train)

        self.models['LightGBM'] = lgbm
        print("✓ LightGBM trained")

    def evaluate_all_models(self) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("MODEL EVALUATION & COMPARISON")
        print("="*70 + "\n")

        results = []

        for model_name, model in self.models.items():
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]

            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            auc = roc_auc_score(self.y_test, y_pred_proba)

            # Store results
            result = {
                'Model': model_name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'AUC-ROC': auc
            }
            results.append(result)

            print(f"{model_name}:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  AUC-ROC:   {auc:.4f}\n")

        results_df = pd.DataFrame(results).sort_values('AUC-ROC', ascending=False)
        self.results['model_comparison'] = results_df

        print("\n✓ Model evaluation complete")
        print(f"\nBest model: {results_df.iloc[0]['Model']} (AUC-ROC: {results_df.iloc[0]['AUC-ROC']:.4f})")

        return results_df

    def plot_confusion_matrices(self) -> None:
        
        n_models = len(self.models)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()

        for idx, (model_name, model) in enumerate(self.models.items()):
            y_pred = model.predict(self.X_test)
            cm = confusion_matrix(self.y_test, y_pred)

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                        cbar=False, square=True)
            axes[idx].set_title(f'{model_name}\nConfusion Matrix', fontweight='bold')
            axes[idx].set_ylabel('Actual')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_xticklabels(['Retained', 'Churned'])
            axes[idx].set_yticklabels(['Retained', 'Churned'])

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Confusion matrices saved to: {VIZ_DIR / 'confusion_matrices.png'}")
        plt.close()

    def plot_roc_curves(self) -> None:
        
        plt.figure(figsize=(10, 8))

        for model_name, model in self.models.items():
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
            auc = roc_auc_score(self.y_test, y_pred_proba)

            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)

        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'roc_curves.png', dpi=300, bbox_inches='tight')
        print(f"✓ ROC curves saved to: {VIZ_DIR / 'roc_curves.png'}")
        plt.close()

    def analyze_feature_importance(self, feature_names: List[str], top_n: int = 15) -> pd.DataFrame:
        
        print("\n" + "="*70)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*70 + "\n")

        # Get feature importance from Random Forest
        rf_model = self.models.get('Random Forest')
        if rf_model:
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': rf_model.feature_importances_
            }).sort_values('Importance', ascending=False)

            print(f"Top {top_n} Most Important Features (Random Forest):")
            print(importance_df.head(top_n).to_string(index=False))

            # Plot feature importance
            plt.figure(figsize=(10, 8))
            top_features = importance_df.head(top_n)
            plt.barh(range(len(top_features)), top_features['Importance'].values)
            plt.yticks(range(len(top_features)), top_features['Feature'].values)
            plt.xlabel('Feature Importance', fontsize=12)
            plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(VIZ_DIR / 'feature_importance.png', dpi=300, bbox_inches='tight')
            print(f"\n✓ Feature importance plot saved to: {VIZ_DIR / 'feature_importance.png'}")
            plt.close()

            self.results['feature_importance'] = importance_df

            return importance_df

        return pd.DataFrame()

    def save_best_model(self, model_name: str = None) -> None:
        
        if model_name is None:
            # Get best model from results
            model_name = self.results['model_comparison'].iloc[0]['Model']

        model = self.models[model_name]
        model_path = MODELS_DIR / f'{model_name.replace(" ", "_").lower()}_model.pkl'

        joblib.dump(model, model_path)
        print(f"\n✓ Best model saved: {model_path}")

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
    print("CHURN PREDICTION - MACHINE LEARNING MODELING")
    print("="*70 + "\n")

    # Load data
    df = load_processed_data()

    # Preprocess data
    print("\n" + "="*70)
    print("DATA PREPROCESSING")
    print("="*70)

    preprocessor = ChurnDataPreprocessor(df)
    df_encoded = preprocessor.encode_categorical_features()

    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    df_scaled = preprocessor.scale_numerical_features(numerical_cols)

    X, y = preprocessor.prepare_features_target()

    # Train-test split
    print("\n" + "="*70)
    print("TRAIN-TEST SPLIT")
    print("="*70 + "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {X_train.shape[0]:,} samples")
    print(f"Test set: {X_test.shape[0]:,} samples")

    # Build models
    print("\n" + "="*70)
    print("MODEL TRAINING")
    print("="*70)

    model_builder = ChurnModelBuilder(X_train, X_test, y_train, y_test)

    # Handle class imbalance
    X_train_balanced, y_train_balanced = model_builder.handle_class_imbalance()

    # Train models
    model_builder.train_logistic_regression(X_train_balanced, y_train_balanced)
    model_builder.train_random_forest(X_train_balanced, y_train_balanced)
    model_builder.train_gradient_boosting(X_train_balanced, y_train_balanced)
    model_builder.train_lightgbm(X_train_balanced, y_train_balanced)

    # Evaluate models
    results_df = model_builder.evaluate_all_models()

    # Generate visualizations
    model_builder.plot_confusion_matrices()
    model_builder.plot_roc_curves()

    # Feature importance
    feature_names = X.columns.tolist()
    model_builder.analyze_feature_importance(feature_names, top_n=15)

    # Save best model
    model_builder.save_best_model()

    # Save results
    results_path = DATA_PROCESSED_DIR / "model_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\n✓ Results saved to: {results_path}")

    print("\n" + "="*70)
    print("MODEL BUILDING COMPLETE")
    print("="*70)
    print(f"\nBest Model: {results_df.iloc[0]['Model']}")
    print(f"AUC-ROC Score: {results_df.iloc[0]['AUC-ROC']:.4f}")
    print(f"\nAll models and results saved to: {MODELS_DIR}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
