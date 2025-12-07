"""
Data processing utilities for the predictive maintenance dashboard.
This module provides functions for data preprocessing, model initialization,
and sample data generation.
"""

import numpy as np
import pandas as pd
import os
import datetime
from models.model_trainer import train_and_save_models

def create_sample_models():
    """
    Create and save sample models if they don't exist.
    This function generates synthetic training data and trains models
    for demonstration purposes.
    """
    try:
        print("Creating sample models...")
        train_and_save_models()
        print("Sample models created successfully!")
    except Exception as e:
        print(f"Error creating sample models: {str(e)}")
        raise

def generate_sample_predictions():
    """
    Generate sample LSTM predictions for demonstration.
    In a real scenario, this would use an actual trained LSTM model.
    
    Returns:
        dict: Dictionary containing sample predictions
    """
    np.random.seed(42)
    
    # Generate realistic-looking predictions
    base_risk = np.random.uniform(0.1, 0.4)
    
    predictions = {
        'panne_1j': base_risk * 100,
        'panne_7j': min(base_risk * 1.5, 0.8) * 100,
        'panne_30j': min(base_risk * 2.0, 0.9) * 100,
        'rul': np.random.uniform(15, 180)  # Remaining useful life in days
    }
    
    return predictions

def validate_csv_data(df):
    """
    Validate uploaded CSV data for LSTM predictions.
    
    Args:
        df (pd.DataFrame): Uploaded DataFrame
        
    Returns:
        tuple: (is_valid, error_message)
    """
    required_columns = [
        'Température', 'Vibration', 'jour_semaine', 'mois',
        'temp_mean_7j', 'temp_std_7j', 'vib_mean_7j', 'vib_std_7j'
    ]
    
    # Check if all required columns are present
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        return False, f"Colonnes manquantes: {missing_columns}"
    
    # Check if we have enough rows
    if len(df) < 14:
        return False, "Il faut au moins 14 lignes de données pour les prédictions LSTM."
    
    # Check for non-numeric values in numeric columns
    numeric_columns = ['Température', 'Vibration', 'temp_mean_7j', 'temp_std_7j', 
                      'vib_mean_7j', 'vib_std_7j']
    
    for col in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                if df[col].isna().any():
                    return False, f"Valeurs non numériques détectées dans la colonne {col}"
            except:
                return False, f"Impossible de convertir la colonne {col} en numérique"
    
    # Check for reasonable value ranges
    if (df['Température'] < 0).any() or (df['Température'] > 200).any():
        return False, "Valeurs de température hors limites (0-200°C)"
    
    if (df['Vibration'] < 0).any() or (df['Vibration'] > 50).any():
        return False, "Valeurs de vibration hors limites (0-50 mm/s)"
    
    if (df['jour_semaine'] < 0).any() or (df['jour_semaine'] > 6).any():
        return False, "Valeurs de jour_semaine invalides (0-6)"
    
    if (df['mois'] < 1).any() or (df['mois'] > 12).any():
        return False, "Valeurs de mois invalides (1-12)"
    
    return True, "Données valides"

def preprocess_sensor_data(temperature, vibration, installation):
    """
    Preprocess sensor data for model prediction.
    
    Args:
        temperature (float): Temperature reading
        vibration (float): Vibration reading
        installation (str): Installation identifier
        
    Returns:
        dict: Preprocessed data ready for model input
    """
    current_time = datetime.datetime.now()
    
    processed_data = {
        'temperature': float(temperature),
        'vibration': float(vibration),
        'installation': installation,
        'timestamp': current_time,
        'day_of_week': current_time.weekday(),
        'month': current_time.month,
        'hour': current_time.hour
    }
    
    return processed_data

def calculate_risk_level(probability):
    """
    Calculate risk level based on failure probability.
    
    Args:
        probability (float): Failure probability (0-1)
        
    Returns:
        tuple: (risk_level, color, icon)
    """
    if probability > 0.8:
        return "Critique", "red", "🔴"
    elif probability > 0.5:
        return "Moyen", "orange", "🟠"
    else:
        return "Faible", "green", "🟢"

def generate_historical_data(current_temp, current_vib, hours=48):
    """
    Generate historical sensor data for visualization.
    
    Args:
        current_temp (float): Current temperature
        current_vib (float): Current vibration
        hours (int): Number of hours of history to generate
        
    Returns:
        pd.DataFrame: Historical data
    """
    np.random.seed(42)
    
    # Generate timestamps
    end_time = datetime.datetime.now()
    timestamps = pd.date_range(end=end_time, periods=hours, freq='H')
    
    # Generate temperature data with some trend and noise
    temp_trend = np.linspace(current_temp - 5, current_temp, hours)
    temp_noise = np.random.normal(0, 2, hours)
    temperature = temp_trend + temp_noise
    temperature = np.clip(temperature, 30, 130)
    
    # Generate vibration data with some correlation to temperature
    vib_base = current_vib + (temperature - current_temp) * 0.02
    vib_noise = np.random.normal(0, 0.5, hours)
    vibration = vib_base + vib_noise
    vibration = np.clip(vibration, 0, 20)
    
    # Create DataFrame
    historical_data = pd.DataFrame({
        'timestamp': timestamps,
        'temperature': temperature,
        'vibration': vibration
    })
    
    return historical_data

def format_kpi_value(value, unit="", delta=None):
    """
    Format KPI values for display.
    
    Args:
        value (float): KPI value
        unit (str): Unit of measurement
        delta (float, optional): Change in value
        
    Returns:
        dict: Formatted KPI data
    """
    formatted_value = f"{value}{unit}"
    
    if delta is not None:
        delta_str = f"{'↗' if delta > 0 else '↘'} {abs(delta)}{unit}"
        delta_color = "normal" if delta > 0 else "inverse"
    else:
        delta_str = None
        delta_color = "normal"
    
    return {
        "value": formatted_value,
        "delta": delta_str,
        "delta_color": delta_color
    }

def export_prediction_history(predictions_df, filename=None):
    """
    Export prediction history to CSV file.
    
    Args:
        predictions_df (pd.DataFrame): Predictions data
        filename (str, optional): Output filename
        
    Returns:
        str: Path to exported file
    """
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"prediction_history_{timestamp}.csv"
    
    predictions_df.to_csv(filename, index=False)
    return filename
