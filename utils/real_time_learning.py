import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import datetime
import os

class RealTimeLearner:
    """
    Classe pour l'apprentissage en temps réel des modèles de prédiction
    """
    
    def __init__(self, model_path="random_forest_model.pkl", scaler_path="scaler_rf.pkl"):
        """
        Initialise le module d'apprentissage en temps réel
        
        Args:
            model_path (str): Chemin vers le fichier du modèle
            scaler_path (str): Chemin vers le fichier du scaler
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.training_history = []
        
        # Charger le modèle et le scaler existants
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            print(f"Modèle et scaler chargés depuis {model_path} et {scaler_path}")
        except Exception as e:
            print(f"Erreur lors du chargement des modèles: {str(e)}")
            # Initialiser un nouveau modèle si le chargement échoue
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.scaler = StandardScaler()
            print("Nouveaux modèles initialisés")
    
    def update_model(self, new_data):
        """
        Met à jour le modèle avec de nouvelles données
        
        Args:
            new_data (pd.DataFrame): Nouvelles données avec Température, Vibration et Panne_Logique
            
        Returns:
            dict: Résultats de l'entraînement avec les métriques de performance
        """
        if len(new_data) == 0:
            return {"success": False, "message": "Aucune donnée fournie pour l'entraînement"}
        
        # Préparation des données
        X = new_data[['Température', 'Vibration']].values
        y = new_data['Panne_Logique'].values
        
        # Mise à jour du scaler et transformation des données
        try:
            # Mettre à jour le scaler avec les nouvelles données
            X_scaled = self.scaler.fit_transform(X)
            
            # Mise à jour partielle du modèle (réentraînement)
            self.model.fit(X_scaled, y)
            
            # Sauvegarder les modèles mis à jour
            self._save_models()
            
            # Enregistrer l'historique d'entraînement
            training_info = {
                "timestamp": datetime.datetime.now(),
                "data_size": len(new_data),
                "positive_samples": sum(y),
                "negative_samples": len(y) - sum(y)
            }
            self.training_history.append(training_info)
            
            return {
                "success": True,
                "message": f"Modèle mis à jour avec {len(new_data)} points de données",
                "training_info": training_info
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Erreur lors de la mise à jour du modèle: {str(e)}"
            }
    
    def _save_models(self):
        """Sauvegarde les modèles mis à jour"""
        try:
            # Créer un dossier de backup si nécessaire
            backup_dir = "model_backups"
            os.makedirs(backup_dir, exist_ok=True)
            
            # Sauvegarde des anciens modèles (avec horodatage)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            if os.path.exists(self.model_path):
                backup_model_path = f"{backup_dir}/rf_model_backup_{timestamp}.pkl"
                os.rename(self.model_path, backup_model_path)
                
            if os.path.exists(self.scaler_path):
                backup_scaler_path = f"{backup_dir}/scaler_backup_{timestamp}.pkl"
                os.rename(self.scaler_path, backup_scaler_path)
            
            # Sauvegarde des nouveaux modèles
            joblib.dump(self.model, self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            
            print(f"Modèles mis à jour sauvegardés dans {self.model_path} et {self.scaler_path}")
            return True
        except Exception as e:
            print(f"Erreur lors de la sauvegarde des modèles: {str(e)}")
            return False
    
    def get_training_history(self):
        """Retourne l'historique des entraînements"""
        return self.training_history
        
    def predict_proba(self, temp, vib):
        """
        Effectue une prédiction avec le modèle mis à jour
        
        Args:
            temp (float): Température
            vib (float): Vibration
            
        Returns:
            float: Probabilité de panne
        """
        try:
            X_input = np.array([[temp, vib]])
            X_scaled = self.scaler.transform(X_input)
            proba = self.model.predict_proba(X_scaled)[0][1]
            return proba
        except Exception as e:
            print(f"Erreur lors de la prédiction: {str(e)}")
            return None