import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def train_xgboost_with_data():
    """
    Entraîne un modèle XGBoost avec les données existantes
    """
    print("Début de l'entraînement du modèle XGBoost...")
    
    try:
        # Charger les données
        df = pd.read_excel('attached_assets/filtered_installations_no_pressure.xlsx')
        print(f"Données chargées: {len(df)} enregistrements")
        
        # Préparation des données
        X = df[['Température', 'Vibration']].values
        y = df['Panne_Logique'].values
        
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
        print("Entraînement du modèle XGBoost...")
        bst = xgb.train(
            params,
            dtrain,
            num_boost_round=100,
            evals=[(dtrain, 'train'), (dtest, 'test')],
            early_stopping_rounds=10,
            verbose_eval=False
        )
        print("Entraînement XGBoost terminé.")
        
        # Évaluation du modèle
        y_pred_proba = bst.predict(dtest)
        y_pred = (y_pred_proba > 0.5).astype(int)
        accuracy = np.sum(y_pred == y_test) / len(y_test)
        
        print(f"Précision du modèle XGBoost: {accuracy:.4f}")
        
        # Sauvegarde du modèle
        model_path = "xgboost_model.pkl"
        scaler_path = "scaler_xgb.pkl"
        
        joblib.dump(bst, model_path)
        joblib.dump(scaler, scaler_path)
        
        print(f"Modèle XGBoost sauvegardé dans {model_path}")
        print(f"Scaler sauvegardé dans {scaler_path}")
        
        return True
    
    except Exception as e:
        print(f"Erreur lors de l'entraînement du modèle XGBoost: {str(e)}")
        return False

if __name__ == "__main__":
    train_xgboost_with_data()