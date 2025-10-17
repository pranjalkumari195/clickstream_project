import pandas as pd
import numpy as np


# Load cleaned train and test data

train = pd.read_csv("data\train_cleaned.csv")
test = pd.read_csv("data\test_cleaned.csv")

print("Data loaded successfully!")
print("Train columns:", train.columns.tolist())
print("Test columns:", test.columns.tolist())

# Fix invalid dates and create timestamp safely

for df in [train, test]:
    # Fill missing or invalid years (e.g., 0 or NaN) with 2020
    df['year'] = df['year'].fillna(2020)
    df.loc[df['year'] < 2000, 'year'] = 2020  # adjust based on your dataset

    # Fill missing month/day with 1
    df['month'] = df['month'].fillna(1)
    df['day'] = df['day'].fillna(1)

    # Convert to integers
    df['year'] = df['year'].astype(int)
    df['month'] = df['month'].astype(int)
    df['day'] = df['day'].astype(int)

    # Clip days and months to valid ranges
    df['month'] = df['month'].clip(1, 12)
    df['day'] = df['day'].clip(1, 31)

    # Create timestamp
    df['timestamp'] = pd.to_datetime(
        df['year'].astype(str) + '-' +
        df['month'].astype(str) + '-' +
        df['day'].astype(str),
        errors='coerce'
    )

    # Fill any remaining invalid timestamps with first day of month
    df['timestamp'] = df['timestamp'].fillna(pd.to_datetime(
        df['year'].astype(str) + '-' +
        df['month'].astype(str) + '-01'
    ))

print("Timestamp created safely!")

# Session Metrics

def create_session_metrics(df):
    session_times = df.groupby('session_id')['timestamp'].agg(['min', 'max'])
    session_times['session_length_days'] = (session_times['max'] - session_times['min']).dt.days + 1
    df = df.merge(session_times['session_length_days'], on='session_id', how='left')

    clicks_per_session = df.groupby('session_id').size().reset_index(name='num_clicks')
    df = df.merge(clicks_per_session, on='session_id', how='left')

    if 'price' in df.columns:
        df['avg_price'] = df.groupby('session_id')['price'].transform('mean')
    if 'price_2' in df.columns:
        df['avg_price_2'] = df.groupby('session_id')['price_2'].transform('mean')

    return df

train = create_session_metrics(train)
test = create_session_metrics(test)
print("Session metrics created!")

# Clickstream Patterns

def create_click_sequences(df):
    df['click_sequence'] = df.groupby('session_id')['page1_main_category'].transform(lambda x: list(x))
    return df

train = create_click_sequences(train)
test = create_click_sequences(test)
print("Clickstream sequences extracted!")

# Behavioral Metrics

def create_behavioral_metrics(df):
    bounce_sessions = df.groupby('session_id')['num_clicks'].max().reset_index()
    bounce_sessions['bounce'] = bounce_sessions['num_clicks'].apply(lambda x: 1 if x == 1 else 0)
    df = df.merge(bounce_sessions[['session_id', 'bounce']], on='session_id', how='left')

    df['exit_page'] = df.groupby('session_id')['page'].transform('last')

    revisit_pattern = df.groupby('session_id')['page1_main_category'].apply(lambda x: x.duplicated().sum()).reset_index(name='num_revisits')
    df = df.merge(revisit_pattern, on='session_id', how='left')

    return df

train = create_behavioral_metrics(train)
test = create_behavioral_metrics(test)
print("Behavioral metrics computed!")

#  Time-based features

for df in [train, test]:
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['hour'] = 0  

print("Time-based features created!")

# Save engineered datasets

train.to_csv("train_features.csv", index=False)
test.to_csv("test_features.csv", index=False)
print("Feature engineering completed and saved!")
