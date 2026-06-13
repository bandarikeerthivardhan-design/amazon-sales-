import os

os.makedirs("output", exist_ok=True)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================================
# 1. DATA COLLECTION & UNDERSTANDING
# =====================================================

df = pd.read_csv("data/amazon.csv")

print("="*50)
print("DATASET SHAPE")
print("="*50)
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns)

print("\nDATA TYPES")
print(df.dtypes)

print("\nDATASET INFO")
print(df.info())

print("\nFIRST 5 ROWS")
print(df.head())

# =====================================================
# 2. DATA CLEANING & PREPROCESSING
# =====================================================

# Missing Values
print("\nMissing Values")
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Clean prices
df['discounted_price'] = (
    df['discounted_price']
    .astype(str)
    .str.replace('₹', '', regex=False)
    .str.replace(',', '', regex=False)
)

df['actual_price'] = (
    df['actual_price']
    .astype(str)
    .str.replace('₹', '', regex=False)
    .str.replace(',', '', regex=False)
)

# Convert prices
df['discounted_price'] = pd.to_numeric(df['discounted_price'], errors='coerce')
df['actual_price'] = pd.to_numeric(df['actual_price'], errors='coerce')

# Clean discount percentage
df['discount_percentage'] = (
    df['discount_percentage']
    .astype(str)
    .str.replace('%', '', regex=False)
)

df['discount_percentage'] = pd.to_numeric(
    df['discount_percentage'],
    errors='coerce'
)

# Clean ratings
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')

# Clean rating count
df['rating_count'] = (
    df['rating_count']
    .astype(str)
    .str.replace(',', '', regex=False)
)

df['rating_count'] = pd.to_numeric(
    df['rating_count'],
    errors='coerce'
)

# Fill missing numeric values
numeric_cols = [
    'discounted_price',
    'actual_price',
    'discount_percentage',
    'rating',
    'rating_count'
]

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

print("\nData Cleaning Completed")

# =====================================================
# 3. FEATURE ENGINEERING
# =====================================================

# Savings Amount
df['saving_amount'] = (
    df['actual_price'] -
    df['discounted_price']
)

# Product Description Length
df['description_length'] = (
    df['about_product']
    .astype(str)
    .apply(len)
)

# Review Length
df['review_length'] = (
    df['review_content']
    .astype(str)
    .apply(len)
)

# =====================================================
# 4. EDA
# =====================================================

print("\nStatistical Summary")
print(df.describe())

print("\nTop Categories")
print(df['category'].value_counts().head(10))

print("\nAverage Rating")
print(df['rating'].mean())

print("\nAverage Discount")
print(df['discount_percentage'].mean())

# =====================================================
# 5. DATA VISUALIZATION
# =====================================================

sns.set_style("whitegrid")

# Rating Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['rating'], bins=20, kde=True)
plt.title("Distribution of Ratings")
plt.tight_layout()
plt.savefig("output/rating_distribution.png")
plt.close()

# Discount Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['discount_percentage'], bins=20)
plt.title("Discount Percentage Distribution")
plt.tight_layout()
plt.savefig("output/discount_distribution.png")
plt.close()

# Top Categories
plt.figure(figsize=(12,6))
df['category'].value_counts().head(10).plot(kind='bar')
plt.title("Top 10 Product Categories")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("output/top_categories.png")
plt.close()

# Price vs Rating
plt.figure(figsize=(8,5))
sns.scatterplot(
    x='discounted_price',
    y='rating',
    data=df
)
plt.title("Price vs Rating")
plt.tight_layout()
plt.savefig("output/price_vs_rating.png")
plt.close()

# Correlation Heatmap
plt.figure(figsize=(10,6))

corr = df[
    [
        'discounted_price',
        'actual_price',
        'discount_percentage',
        'rating_count',
        'rating',
        'saving_amount',
        'description_length',
        'review_length'
    ]
].corr()

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("output/correlation_heatmap.png")
plt.close()

# =====================================================
# 6. PREDICTIVE MODEL
# Predict Product Rating
# =====================================================

features = [
    'discounted_price',
    'actual_price',
    'discount_percentage',
    'rating_count',
    'saving_amount',
    'description_length',
    'review_length'
]

X = df[features]
y = df['rating']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# =====================================================
# 7. MODEL EVALUATION
# =====================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    predictions
)

print("\nMODEL PERFORMANCE")
print("="*50)
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# =====================================================
# 8. FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance")
print(importance)

plt.figure(figsize=(10,5))
sns.barplot(
    x='Importance',
    y='Feature',
    data=importance
)

plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("output/feature_importance.png")
plt.close()

# =====================================================
# 9. BUSINESS INSIGHTS
# =====================================================

print("\nBUSINESS INSIGHTS")
print("="*50)

print(
    f"Average Product Rating: "
    f"{df['rating'].mean():.2f}"
)

print(
    f"Average Discount: "
    f"{df['discount_percentage'].mean():.2f}%"
)

print(
    f"Average Selling Price: ₹"
    f"{df['discounted_price'].mean():.2f}"
)

print(
    f"Average Original Price: ₹"
    f"{df['actual_price'].mean():.2f}"
)

print("\nTop 5 Categories")

print(
    df['category']
    .value_counts()
    .head(5)
)
# =====================================================
# 10. PRESENT VS PREDICTED COMPARISON
# =====================================================

comparison = pd.DataFrame({
    "Actual_Rating": y_test.values,
    "Predicted_Rating": predictions
})

comparison.to_csv(
    "output/predicted_vs_actual.csv",
    index=False
)

print("\nACTUAL VS PREDICTED SAMPLE")
print(comparison.head(20))

# =====================================================
# ACTUAL VS PREDICTED GRAPH
# =====================================================

plt.figure(figsize=(12,6))

plt.plot(
    comparison["Actual_Rating"].values[:50],
    label="Actual Rating"
)

plt.plot(
    comparison["Predicted_Rating"].values[:50],
    label="Predicted Rating"
)

plt.title("Actual vs Predicted Product Ratings")
plt.xlabel("Products")
plt.ylabel("Rating")
plt.legend()

plt.tight_layout()
plt.savefig("output/actual_vs_predicted.png")
plt.close()

# =====================================================
# ANALYSIS REPORT
# =====================================================

analysis_report = f"""
AMAZON SALES ANALYSIS REPORT
==================================================

Dataset Shape:
{df.shape}

Average Product Rating:
{df['rating'].mean():.2f}

Average Discount:
{df['discount_percentage'].mean():.2f}%

Average Selling Price:
₹{df['discounted_price'].mean():.2f}

Average Original Price:
₹{df['actual_price'].mean():.2f}

MODEL PERFORMANCE
==================================================

MAE: {mae}

MSE: {mse}

RMSE: {rmse}

R2 Score: {r2}

TOP 5 CATEGORIES
==================================================

{df['category'].value_counts().head(5)}

FEATURE IMPORTANCE
==================================================

{importance.to_string(index=False)}
"""

with open(
    "output/analysis_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(analysis_report)

# =====================================================
# FUTURE PREDICTION REPORT
# =====================================================

future_report = f"""
FUTURE PREDICTION REPORT
==================================================

Model Used:
Random Forest Regressor

Prediction Target:
Product Rating

Features Used:
1. Discounted Price
2. Actual Price
3. Discount Percentage
4. Rating Count
5. Saving Amount
6. Description Length
7. Review Length

Model Accuracy Metrics

MAE  : {mae}

RMSE : {rmse}

R2 Score : {r2}

Conclusion:
The model predicts future product ratings based on
pricing, discounts, reviews, and customer engagement.

Generated Files:

1. actual_vs_predicted.png
2. predicted_vs_actual.csv
3. analysis_report.txt
4. future_prediction_report.txt
"""

with open(
    "output/future_prediction_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(future_report)

print("\nAll reports and graphs saved successfully!")
