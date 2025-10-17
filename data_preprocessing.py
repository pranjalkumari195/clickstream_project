import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import numpy as np

# Load the datasets

train = pd.read_csv("train_data.csv")
test = pd.read_csv("test_data.csv")

print("Data loaded successfully!")
print("Train shape:", train.shape)
print("Test shape:", test.shape)

# Handle missing values

# Separate numerical and categorical columns
num_cols = train.select_dtypes(include=['int64', 'float64']).columns
cat_cols = train.select_dtypes(include=['object']).columns

# Fill numerical missing values with mean
for col in num_cols:
    train[col] = train[col].fillna(train[col].mean())
    test[col] = test[col].fillna(test[col].mean())

# Fill categorical missing values with mode (most frequent value)
for col in cat_cols:
    train[col] = train[col].fillna(train[col].mode()[0])
    test[col] = test[col].fillna(test[col].mode()[0])

print("Missing values handled!")

# Encode categorical features

label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col])
    label_encoders[col] = le

    # Handle unseen categories in test set
    test[col] = test[col].map(lambda s: s if s in le.classes_ else '<unknown>')
    le_classes = np.append(le.classes_, '<unknown>')
    le.classes_ = le_classes
    test[col] = le.transform(test[col])

print("Categorical encoding done! (with unseen category handling)")

# Scaling numerical features

scaler = StandardScaler()
train[num_cols] = scaler.fit_transform(train[num_cols])
test[num_cols] = scaler.transform(test[num_cols])

print("Scaling completed!")

# 5️⃣ Save preprocessed data

train.to_csv("train_cleaned.csv", index=False)
test.to_csv("test_cleaned.csv", index=False)

print("Preprocessed data saved successfully!")
print("Saved files: train_cleaned.csv, test_cleaned.csv")
