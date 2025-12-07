"""
Model training utilities for predictive maintenance dashboard.
This module provides functions to train Random Forest and LSTM models
for failure prediction based on sensor data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

def create_synthetic_training_data(n_samples=10000):
    """
    Create synthetic training data for demonstration purposes.
    In a real scenario, this would be replaced with actual historical data.
    
    Args:
        n_samples (int): Number of samples to generate
        
    Returns:
        pd.DataFrame: Synthetic training data
    """
    np.random.seed(42)
    
    # Generate base sensor readings
    temperature = np.random.normal(80, 15, n_samples)
    vibration = np.random.normal(5, 2, n_samples)
    
    # Clip values to reasonable ranges
    temperature = np.clip(temperature, 30, 130)
    vibration = np.clip(vibration, 0, 20)
    
    # Create failure labels based on realistic conditions
    # Higher probability of failure when temperature > 100 or vibration > 8
    failure_prob = np.zeros(n_samples)
    
    for i in range(n_samples):
        base_prob = 0.05  # Base failure probability
        
        # Temperature contribution
        if temperature[i] > 100:
            base_prob += 0.3
        elif temperature[i] > 85:
            base_prob += 0.1
            
        # Vibration contribution
        if vibration[i] > 8:
            base_prob += 0.4
        elif vibration[i] > 6:
            base_prob += 0.15
            
        # Combined effect
        if temperature[i] > 95 and vibration[i] > 7:
            base_prob += 0.2
            
        failure_prob[i] = min(base_prob, 0.95)  # Cap at 95%
    
    # Generate binary failure labels
    failure = np.random.binomial(1, failure_prob)
    
    # Add some temporal features
    dates = pd.date_range(start='2023-01-01', periods=n_samples, freq='H')
    day_of_week = dates.dayofweek
    month = dates.month
    hour = dates.hour
    
    # Create DataFrame
    data = pd.DataFrame({
        'Température': temperature,
        'Vibration': vibration,
        'jour_semaine': day_of_week,
        'mois': month,
        'heure': hour,
        'failure': failure,
        'date': dates
    })
    
    # Add rolling statistics (simplified for demonstration)
    data['temp_mean_7j'] = data['Température'].rolling(window=168, min_periods=1).mean()
    data['temp_std_7j'] = data['Température'].rolling(window=168, min_periods=1).std().fillna(0)
    data['vib_mean_7j'] = data['Vibration'].rolling(window=168, min_periods=1).mean()
    data['vib_std_7j'] = data['Vibration'].rolling(window=168, min_periods=1).std().fillna(0)
    
    return data

def train_random_forest_model(data):
    """
    Train a Random Forest model for failure prediction.
    
    Args:
        data (pd.DataFrame): Training data with features and labels
        
    Returns:
        tuple: (trained_model, scaler, accuracy)
    """
    # Select features for Random Forest
    feature_columns = ['Température', 'Vibration']
    X = data[feature_columns].values
    y = data['failure'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced'
    )
    
    rf_model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = rf_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Random Forest Accuracy: {accuracy:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return rf_model, scaler, accuracy

def save_models(rf_model, scaler):
    """
    Save trained models to disk.
    
    Args:
        rf_model: Trained Random Forest model
        scaler: Fitted StandardScaler
    """
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save models
    joblib.dump(rf_model, 'random_forest_model.pkl')
    joblib.dump(scaler, 'scaler_rf.pkl')
    
    print("Models saved successfully!")
    print("- random_forest_model.pkl")
    print("- scaler_rf.pkl")

def train_and_save_models():
    """
    Main function to train and save all models.
    """
    print("Generating synthetic training data...")
    training_data = create_synthetic_training_data(n_samples=10000)
    
    print(f"Training data shape: {training_data.shape}")
    print(f"Failure rate: {training_data['failure'].mean():.3f}")
    
    print("\nTraining Random Forest model...")
    rf_model, scaler, accuracy = train_random_forest_model(training_data)
    
    print("\nSaving models...")
    save_models(rf_model, scaler)
    
    return training_data, rf_model, scaler

if __name__ == "__main__":
    # Train and save models
    data, model, scaler = train_and_save_models()
    
    # Example prediction
    print("\nExample prediction:")
    test_temp, test_vib = 95, 8.5
    X_test = scaler.transform([[test_temp, test_vib]])
    prob = model.predict_proba(X_test)[0][1]
    print(f"Temperature: {test_temp}°C, Vibration: {test_vib} mm/s")
    print(f"Failure probability: {prob:.3f}")
