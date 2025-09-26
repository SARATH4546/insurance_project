import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Compute project root once
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))

def load_data():
    csv_path = os.path.join(PROJECT_ROOT, 'data', 'insurance.csv')
    return pd.read_csv(csv_path)

def preprocess(df):
    # 1. Drop missing values
    df = df.dropna()

    # 2. Split features/label
    X = df[['Age', 'EstimatedSalary']]
    y = df['Purchased']

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Scale
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # 5. Ensure models directory exists
    models_dir = os.path.join(PROJECT_ROOT, 'models')
    os.makedirs(models_dir, exist_ok=True)

    # 6. Save scaler
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)

    return X_train_scaled, X_test_scaled, y_train, y_test
