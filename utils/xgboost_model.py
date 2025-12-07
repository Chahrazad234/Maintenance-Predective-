import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def train_xgboost_model(data, save_path="xgboost_model.pkl"):
    """
    Entraîne un modèle XGBoost sur les données fournies
    
    Args:
        data (pd.DataFrame): DataFrame contenant les colonnes 'Température', 'Vibration' et 'Panne_Logique'
        save_path (str): Chemin où sauvegarder le modèle entraîné
        
    Returns:
        tuple: (modèle XGBoost, scaler)
    """
    if len(data) == 0:
        print("Erreur: aucune donnée fournie pour l'entraînement")
        return None, None
        
    # Préparation des données
    X = data[['Température', 'Vibration']].values
    y = data['Panne_Logique'].values
    
    # Normalisation des données
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Séparation en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y if len(set(y)) > 1 else None
    )
    
    # Préparation des données pour XGBoost
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)
    
    # Paramètres
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'eta': 0.1,
        'max_depth': 4,
        'min_child_weight': 2,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': np.sum(y == 0) / np.sum(y == 1) if np.sum(y == 1) > 0 else 1
    }
    
    # Entraînement
    print("Début de l'entraînement XGBoost...")
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        evals=[(dtrain, 'train'), (dtest, 'test')],
        early_stopping_rounds=10,
        verbose_eval=True
    )
    print("Entraînement XGBoost terminé.")
    
    # Évaluation du modèle
    y_pred_proba = bst.predict(dtest)
    y_pred = (y_pred_proba > 0.5).astype(int)
    accuracy = np.sum(y_pred == y_test) / len(y_test)
    
    print(f"Précision du modèle XGBoost: {accuracy:.4f}")
    
    # Sauvegarde du modèle
    model_path = save_path
    scaler_path = "scaler_xgb.pkl"
    
    joblib.dump(bst, model_path)
    joblib.dump(scaler, scaler_path)
    
    print(f"Modèle XGBoost sauvegardé dans {model_path}")
    print(f"Scaler sauvegardé dans {scaler_path}")
    
    return bst, scaler

def predict_with_xgboost(model, scaler, temp, vib):
    """
    Fait une prédiction avec le modèle XGBoost
    
    Args:
        model: Modèle XGBoost entraîné
        scaler: Scaler utilisé lors de l'entraînement
        temp (float): Température
        vib (float): Vibration
        
    Returns:
        float: Probabilité de panne prédite
    """
    # Préparation des données
    X = np.array([[temp, vib]])
    X_scaled = scaler.transform(X)
    
    # Conversion en DMatrix
    dmatrix = xgb.DMatrix(X_scaled)
    
    # Prédiction
    proba = model.predict(dmatrix)[0]
    
    return proba

def initialize_xgboost(data=None):
    """
    Initialise ou entraîne un modèle XGBoost
    
    Args:
        data (pd.DataFrame, optional): Données pour l'entraînement si le modèle n'existe pas
        
    Returns:
        tuple: (modèle XGBoost, scaler)
    """
    model_path = "xgboost_model.pkl"
    scaler_path = "scaler_xgb.pkl"
    
    # Essayer de charger le modèle existant
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        print(f"Modèle XGBoost chargé depuis {model_path}")
        return model, scaler
    except:
        print("Modèle XGBoost non trouvé, entraînement d'un nouveau modèle...")
        if data is not None and len(data) > 0:
            return train_xgboost_model(data, model_path)
        else:
            print("Données insuffisantes pour l'entraînement")
            return None, None