# utils/preprocessing.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
import os

# -----------------------------
# Paths to save preprocessing objects
# -----------------------------
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
IMPUTER_PATH = os.path.join(MODEL_DIR, 'imputer.pkl')
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, 'label_encoder.pkl')

# -----------------------------
# Load dataset function
# -----------------------------
def load_dataset(csv_path):
    """
    Load CSV dataset into a pandas DataFrame
    """
    df = pd.read_csv(csv_path)
    return df

# -----------------------------
# Preprocessing function
# -----------------------------
def preprocess_data(df, target_column='koi_disposition'):
    """
    Perform preprocessing on the exoplanet dataset:
    - Handle missing values
    - Encode categorical labels
    - Scale numeric features
    """
    # -----------------------------
    # Separate features and target
    # -----------------------------
    selected_columns = [ 'planet_radius_earth', 'transit_depth', 'orbital_period_days',
                        'equilibrium_temp_k', 'transit_duration', 'star_metallicity', 'dec.1',
                        'dec', 'ra.1', 'ra', 'star_teff_k', 'star_mass_solar',
                        'star_radius_solar', 'star_logg'
    ]

    df_selected = df[selected_columns]
    X = df_selected
    y = df['disposition']

    # -----------------------------
    # Handle missing values
    # -----------------------------
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    # -----------------------------
    # Encode target labels
    # -----------------------------
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # -----------------------------
    # Scale features
    # -----------------------------
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns)

    # -----------------------------
    # Save preprocessing objects
    # -----------------------------
    joblib.dump(imputer, IMPUTER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return X_scaled, y_encoded

# -----------------------------
# Transform new data using saved objects
# -----------------------------
def transform_new_data(df):
    """
    Transform new incoming data using saved preprocessing objects
    """
    # Load preprocessing objects
    imputer = joblib.load(IMPUTER_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Handle missing values
    X_imputed = pd.DataFrame(imputer.transform(df), columns=df.columns)
    
    # Scale features
    X_scaled = pd.DataFrame(scaler.transform(X_imputed), columns=X_imputed.columns)

    return X_scaled

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.getcwd(), ".."))
    data_dir = os.path.join(base_dir, "notebooks\cleaned_aggregated_exoplanet_dataset.csv")
    df = load_dataset(data_dir)
    X, y = preprocess_data(df)
    print("Preprocessing complete. Features and target are ready for model training.")
