# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Clickstream Analytics Dashboard", layout="wide")

# Sidebar - File Upload
st.sidebar.header("Upload Your CSV")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("### Uploaded Dataset", data.head())
else:
    st.warning("Please upload a CSV file to continue.")
    st.stop()
# Preprocessing
# Select numeric columns only
numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns
X = data[numeric_cols]
# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Classification - Conversion Prediction
st.subheader("Conversion Prediction (Classification)")
# For demo, train a temporary classifier if no target
if 'converted' not in data.columns:
    np.random.seed(42)
    data['converted'] = np.random.choice([0, 1], size=len(data))

y = data['converted']
clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
clf.fit(X_scaled, y)

# Predict on the uploaded data
pred_class = clf.predict(X_scaled)
data['Predicted_Conversion'] = pred_class
st.write("### Predicted Conversion", data[['Predicted_Conversion']].head())
# Regression - Revenue Estimation
st.subheader("Revenue Estimation (Regression)")
if 'price' in numeric_cols:
    reg = LinearRegression()
    reg.fit(X_scaled, data['price'])
    data['Estimated_Revenue'] = reg.predict(X_scaled)
    st.write("### Estimated Revenue", data[['Estimated_Revenue']].head())
else:
    st.warning("No 'price' column found for regression.")
# Clustering - Customer Segmentation
st.subheader("Customer Segmentation (Clustering)")
n_clusters = st.slider("Select number of clusters", 2, 10, 3)
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
data['Cluster'] = clusters
st.write("### Cluster Assignment", data[['Cluster']].head())
# Visualizations
st.subheader("Data Visualizations")
# Example: Conversion Pie Chart
st.write("### Conversion Distribution")
fig1, ax1 = plt.subplots()
data['Predicted_Conversion'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax1)
st.pyplot(fig1)
# Example: Revenue Histogram
if 'Estimated_Revenue' in data.columns:
    st.write("### Estimated Revenue Histogram")
    fig2, ax2 = plt.subplots()
    sns.histplot(data['Estimated_Revenue'], bins=20, kde=True, ax=ax2)
    st.pyplot(fig2)
# Example: Cluster Bar Chart
st.write("### Cluster Distribution")
fig3, ax3 = plt.subplots()
data['Cluster'].value_counts().plot.bar(ax=ax3)
st.pyplot(fig3)

st.success("Clickstream analysis completed!")
