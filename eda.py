import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load preprocessed train data

train = pd.read_csv("data\train_cleaned.csv")
test = pd.read_csv("data\test_cleaned.csv")

print("Data loaded successfully!")
print("Train shape:", train.shape)
print("Columns:", train.columns)

# Basic Data Overview

print("\n--- Data Info ---")
print(train.info())

print("\n--- Missing Values ---")
print(train.isnull().sum())

print("\n--- Statistical Summary ---")
print(train.describe())

# Visualizations

# a) Histogram for numerical columns
num_cols = train.select_dtypes(include=['int64', 'float64']).columns
train[num_cols].hist(figsize=(12, 10), bins=20, color='skyblue')
plt.suptitle("Histograms of Numerical Features")
plt.show()

# b) Bar chart for categorical columns
cat_cols = train.select_dtypes(include=['int']).columns  # after encoding, categories are int
for col in cat_cols:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=col, data=train, palette='Set2')
    plt.title(f"Bar Chart of {col}")
    plt.show()

# c) Pair plot (scatter relationships between numerical features)

selected_cols = num_cols[:5]  # first 5 numerical features
sns.pairplot(train[selected_cols])
plt.suptitle("Pair Plot of Selected Numerical Features", y=1.02)
plt.show()

# Session Analysis

# Example numerical session metrics: 'session_duration', 'page_views', 'bounce_rate'
if 'session_duration' in train.columns:
    plt.figure(figsize=(8, 4))
    sns.histplot(train['session_duration'], bins=50, kde=True, color='salmon')
    plt.title("Session Duration Distribution")
    plt.show()

if 'page_views' in train.columns:
    plt.figure(figsize=(8, 4))
    sns.histplot(train['page_views'], bins=50, kde=True, color='lightgreen')
    plt.title("Page Views Distribution")
    plt.show()

# Correlation Analysis

plt.figure(figsize=(12, 10))
corr_matrix = train.corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', cbar=True)
plt.title("Correlation Heatmap")
plt.show()

# Time-based Analysis

# Assuming there is a 'timestamp' column in datetime format
if 'timestamp' in train.columns:
    train['timestamp'] = pd.to_datetime(train['timestamp'])
    train['hour'] = train['timestamp'].dt.hour
    train['day_of_week'] = train['timestamp'].dt.dayofweek

    # Hour of the day distribution
    plt.figure(figsize=(10, 4))
    sns.countplot(x='hour', data=train, palette='cool')
    plt.title("Sessions by Hour of the Day")
    plt.show()

    # Day of the week distribution
    plt.figure(figsize=(10, 4))
    sns.countplot(x='day_of_week', data=train, palette='magma')
    plt.title("Sessions by Day of the Week (0=Mon, 6=Sun)")
    plt.show()

print("EDA Completed Successfully!")
