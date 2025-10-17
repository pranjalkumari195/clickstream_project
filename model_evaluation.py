import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


# Load dataset

data_path = "data\train_features.csv"
df = pd.read_csv(data_path)
print(f"Loaded dataset: {data_path}, shape: {df.shape}")
# Check or create target

if 'converted' not in df.columns or df['converted'].nunique() < 2:
    print("❌ Target 'converted' missing or single-class. Creating placeholder target for testing...")
    np.random.seed(42)
    df['converted'] = np.random.choice([0, 1], size=len(df))

print(" Target column 'converted' ready.")
print(df['converted'].value_counts())
# Train/Test split

X = df.drop(columns=['converted'])
y = df['converted']

# Remove non-numeric columns (XGBoost / Logistic Regression require numeric features)
non_numeric_cols = X.select_dtypes(include=['object']).columns
X = X.drop(columns=non_numeric_cols)
print(f"Numeric columns used for training: {X.columns.tolist()}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f" Train/Test split done. Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# Feature scaling for Logistic Regression

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Train Logistic Regression

print("Training Logistic Regression...")
lr = LogisticRegression(max_iter=500, random_state=42)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

# Train XGBoost Classifier

print("Training XGBoost Classifier...")
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)
# Evaluation function

def evaluate_model(y_true, y_pred, model_name="Model"):
    print(f"\n--- {model_name} Evaluation ---")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))
    try:
        print("ROC-AUC:", roc_auc_score(y_true, y_pred))
    except:
        print("ROC-AUC: N/A")
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

# Evaluate models
evaluate_model(y_test, y_pred_lr, "Logistic Regression")
evaluate_model(y_test, y_pred_xgb, "XGBoost Classifier")
