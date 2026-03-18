"""
Multiple Linear Regression Project: Predict Startup Profitability
===================================================================
Course: AI (ML | DL) Foundation Course
Institution: Corvit / NAVTTC / SAI
Dataset: 50 Startups (R&D Spend, Administration, Marketing Spend, State -> Profit)

This script implements a complete ML pipeline to predict startup profits
based on spending across R&D, Administration, and Marketing departments.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings('ignore')

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid')


# =============================================================================
# STEP 1: Load & Inspect the Dataset
# =============================================================================

def load_and_inspect_data(filepath):
    """Load dataset and display basic information."""
    df = pd.read_csv(filepath)

    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nColumns: {list(df.columns)}")

    print("\n--- First 5 Rows ---")
    print(df.head())

    print("\n--- Data Types & Null Values ---")
    print(df.info())

    print("\n--- Statistical Summary ---")
    print(df.describe())

    return df


# =============================================================================
# STEP 2: Exploratory Data Analysis (EDA)
# =============================================================================

def perform_eda(df):
    """Perform exploratory data analysis with visualizations."""
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Check for missing values
    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # Correlation Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    # plt.savefig('correlation_heatmap.png', dpi=150)  # Disabled due to disk space
    plt.show(block=False)

    # Pairplot
    sns.pairplot(df, hue='State', diag_kind='kde')
    plt.suptitle('Feature Relationships by State', y=1.02)
    plt.tight_layout()
    # plt.savefig('pairplot.png', dpi=150)  # Disabled due to disk space
    plt.show(block=False)

    # Profit Distribution
    plt.figure(figsize=(8, 4))
    sns.histplot(df['Profit'], kde=True, bins=15)
    plt.title('Distribution of Startup Profit')
    plt.xlabel('Profit ($)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('profit_distribution.png', dpi=150)
    plt.show(block=False)

    # State Distribution
    plt.figure(figsize=(6, 4))
    state_counts = df['State'].value_counts()
    sns.barplot(x=state_counts.index, y=state_counts.values, palette='viridis')
    plt.title('Startups by State')
    plt.xlabel('State')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('state_distribution.png', dpi=150)
    plt.show(block=False)


# =============================================================================
# STEP 3: Data Preprocessing
# =============================================================================

def preprocess_data(df):
    """Preprocess data: encode categorical variables and separate features/target."""
    # One-Hot Encode the 'State' column (drop_first=True to avoid dummy variable trap)
    df_encoded = pd.get_dummies(df, columns=['State'], drop_first=True)

    print("\n--- Encoded DataFrame ---")
    print(df_encoded.head())

    # Separate Features (X) and Target (y)
    X = df_encoded.drop('Profit', axis=1)
    y = df_encoded['Profit']

    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"\nFeatures: {list(X.columns)}")

    return X, y, df_encoded


# =============================================================================
# STEP 4: Train/Test Split
# =============================================================================

def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print("\n--- Data Split ---")
    print(f"Training set: {X_train.shape[0]} samples ({100 * (1-test_size):.0f}%)")
    print(f"Test set:     {X_test.shape[0]} samples ({100 * test_size:.0f}%)")

    return X_train, X_test, y_train, y_test


# =============================================================================
# STEP 5: Train the Multiple Linear Regression Model
# =============================================================================

def train_model(X_train, y_train):
    """Train the Linear Regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nIntercept: {model.intercept_:.2f}")
    print("\nFeature Coefficients:")
    for feature, coef in zip(X_train.columns, model.coef_):
        print(f"  {feature:25s} -> {coef:>12.2f}")

    return model


# =============================================================================
# STEP 6: Make Predictions
# =============================================================================

def make_predictions(model, X_test, y_test):
    """Generate predictions on test data."""
    y_pred = model.predict(X_test)

    # Create comparison DataFrame
    comparison = pd.DataFrame({
        'Actual Profit': y_test.values,
        'Predicted Profit': y_pred,
        'Difference': y_test.values - y_pred
    })

    print("\n--- Prediction Results ---")
    print(comparison.to_string(index=False))

    return y_pred, comparison


# =============================================================================
# STEP 7: Model Evaluation
# =============================================================================

def evaluate_model(y_test, y_pred):
    """Evaluate model using standard regression metrics."""
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION METRICS")
    print("=" * 60)
    print(f"  R2 Score : {r2:.4f}")
    print(f"  MAE      : ${mae:,.2f}")
    print(f"  MSE      : ${mse:,.2f}")
    print(f"  RMSE     : ${rmse:,.2f}")
    print("=" * 60)

    return r2, mae, mse, rmse


# =============================================================================
# STEP 8: Visualize Results
# =============================================================================

def visualize_results(y_test, y_pred, X):
    """Create visualization plots for model results."""
    # Actual vs Predicted Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolors='k', s=80)
    line_range = [y_test.min(), y_test.max()]
    plt.plot(line_range, line_range, 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('Actual Profit ($)')
    plt.ylabel('Predicted Profit ($)')
    plt.title('Actual vs Predicted Startup Profit')
    plt.legend()
    plt.tight_layout()
    plt.savefig('actual_vs_predicted.png', dpi=150)
    plt.show(block=False)

    # Residual Distribution
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 4))
    sns.histplot(residuals, kde=True, bins=10)
    plt.axvline(x=0, color='red', linestyle='--')
    plt.title('Distribution of Residuals')
    plt.xlabel('Residual (Actual - Predicted)')
    plt.tight_layout()
    plt.savefig('residual_distribution.png', dpi=150)
    plt.show(block=False)

    return residuals


# =============================================================================
# STEP 9: Feature Importance Analysis
# =============================================================================

def analyze_feature_importance(model, X):
    """Analyze and visualize feature importance via coefficients."""
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', key=abs, ascending=True)

    print("\n--- Feature Importance ---")
    print(importance.to_string(index=False))

    plt.figure(figsize=(8, 5))
    colors = ['green' if c > 0 else 'red' for c in importance['Coefficient']]
    plt.barh(importance['Feature'], importance['Coefficient'], color=colors)
    plt.xlabel('Coefficient Value')
    plt.title('Feature Importance (MLR Coefficients)')
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    plt.show(block=False)

    return importance


# =============================================================================
# STEP 10: Predict Profit for New Startup
# =============================================================================

def predict_new_startup(model, X_columns):
    """Predict profit for a new startup."""
    # Example: R&D=160000, Admin=130000, Marketing=300000, State_Florida=0, State_New York=1
    new_startup = pd.DataFrame({
        'R&D Spend': [160000],
        'Administration': [130000],
        'Marketing Spend': [300000],
        'State_New York': [1],
        'State_Florida': [0]
    })

    # Ensure column order matches training data
    new_startup = new_startup[X_columns]

    predicted_profit = model.predict(new_startup)
    print(f"\n--- New Startup Prediction ---")
    print(f"Input: R&D=${160000:,}, Admin=${130000:,}, Marketing=${300000:,}, State=New York")
    print(f"Predicted Profit: ${predicted_profit[0]:,.2f}")

    return predicted_profit


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main function to run the complete ML pipeline."""
    # Configuration
    DATA_PATH = '50_Startups.csv'

    print("\n" + "=" * 60)
    print("STARTUP PROFIT PREDICTION - MLR PIPELINE")
    print("=" * 60)

    # Step 1: Load and inspect data
    df = load_and_inspect_data(DATA_PATH)

    # Step 2: Perform EDA
    perform_eda(df)

    # Step 3: Preprocess data
    X, y, df_encoded = preprocess_data(df)

    # Step 4: Split data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Step 5: Train model
    model = train_model(X_train, y_train)

    # Step 6: Make predictions
    y_pred, comparison = make_predictions(model, X_test, y_test)

    # Step 7: Evaluate model
    r2, mae, mse, rmse = evaluate_model(y_test, y_pred)

    # Step 8: Visualize results
    residuals = visualize_results(y_test, y_pred, X)

    # Step 9: Feature importance
    importance = analyze_feature_importance(model, X)

    # Step 10: Predict for new startup
    predict_new_startup(model, X.columns)

    # Summary
    print("\n" + "=" * 60)
    print("CONCLUSION & KEY TAKEAWAYS")
    print("=" * 60)
    print(f"""
1. R² Score: {r2:.4f}
   - The model explains {r2*100:.1f}% of variance in profit

2. Most Important Feature: R&D Spend
   - Higher R&D investment strongly correlates with higher profit

3. State Impact:
   - Location has relatively minor impact on profit
   - Focus should be on R&D and Marketing spending

4. Limitations:
   - Small dataset (50 samples)
   - Assumes linear relationships
   - May be affected by outliers

5. Next Steps:
   - Collect more data
   - Try polynomial features
   - Consider regularization (Ridge/Lasso)
   - Check for outliers
""")

    print("\nPipeline completed successfully!")
    return model, X, y


if __name__ == "__main__":
    main()