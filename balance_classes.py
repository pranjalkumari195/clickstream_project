import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# Load feature-engineered dataset

try:
    data = pd.read_csv("train_features.csv")
except FileNotFoundError:
    print("❌ train_features.csv not found! Make sure to run feature_engineering.py first.")
    exit()

if data.empty:
    print("❌ Dataset is empty! Cannot balance classes.")
    exit()

print("Data loaded. Shape:", data.shape)
print("Columns:", data.columns.tolist())

# Identify target column

target_col = "converted"  

if target_col not in data.columns:
    print(f"❌ Target column '{target_col}' not found in dataset!")
    exit()

# Check class distribution

print("\n--- Class Distribution ---")
print(data[target_col].value_counts())
print("Class ratio:")
print(data[target_col].value_counts(normalize=True))

# Prepare features and target

X = data.drop(columns=[target_col])
y = data[target_col]

# Scale numerical features

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
scaler = StandardScaler()

if len(num_cols) > 0:
    X[num_cols] = scaler.fit_transform(X[num_cols])
    print(f"Scaled numerical columns: {num_cols}")
else:
    print("No numerical columns to scale")

# Apply SMOTE

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

print("Classes balanced using SMOTE!")
print("Resampled shape:", X_res.shape, y_res.shape)
print("New class distribution:")
print(pd.Series(y_res).value_counts())

# Save balanced dataset

balanced_data = pd.concat([X_res, y_res], axis=1)
balanced_data.to_csv("train_features_balanced.csv", index=False)
print("Balanced dataset saved as 'train_features_balanced.csv'")
