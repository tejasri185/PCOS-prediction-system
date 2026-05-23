import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(path):
    df = pd.read_csv(path)

    # Drop unwanted columns
    df.drop(columns=['Sl. No', 'Patient File No.', 'Unnamed: 44'], inplace=True, errors='ignore')

    # Rename target column
    df.rename(columns={'PCOS (Y/N)': 'PCOS'}, inplace=True)

    # Convert Y/N to 1/0
    df.replace({'Y': 1, 'N': 0}, inplace=True)

    # Handle missing values
    for col in df.select_dtypes(include=np.number).columns:
        df[col].fillna(df[col].mean(), inplace=True)

    # Convert object columns to numeric
    for col in df.select_dtypes(include='object').columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df.fillna(df.mean(), inplace=True)

    # Split features and target
    X = df.drop('PCOS', axis=1)
    y = df['PCOS']

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Convert back to DataFrame (IMPORTANT)
    X = pd.DataFrame(X_scaled, columns=X.columns)

    return X, y