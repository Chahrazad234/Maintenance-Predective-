from fpdf import FPDF
import pandas as pd
import matplotlib.pyplot as plt
import os
import datetime

class InstallationReport(FPDF):
    """Classe pour générer des rapports PDF pour les installations"""
    
    def __init__(self):
        super().__init__()
        self.WIDTH = 210
        self.HEIGHT = 297
        
    def header(self):
        # Logo
        # self.image('logo.png', 10, 8, 33)
        # Arial bold 15
        self.set_font('Arial', 'B', 15)
        # Titre
        self.cell(self.WIDTH - 20, 10, 'Rapport Analyse Prédictive', 0, 1, 'C')
        # Date
        self.set_font('Arial', '', 10)
        self.cell(self.WIDTH - 20, 10, f'Généré le {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}', 0, 1, 'C')
        # Line break
        self.ln(10)
        
    def footer(self):
        # Position at 1.5 cm from bottom
        self.set_y(-15)
        # Arial italic 8
        self.set_font('Arial', 'I', 8)
        # Page number
        self.cell(0, 10, 'Page ' + str(self.page_no()) + '/{nb}', 0, 0, 'C')
        
    def installation_title(self, name):
        # Arial 12
        self.set_font('Arial', 'B', 14)
        # Background color
        self.set_fill_color(200, 220, 255)
        # Title
        self.cell(0, 6, f'Installation: {name}', 0, 1, 'L', True)
        # Line break
        self.ln(4)
        
    def section_title(self, title):
        # Arial 12
        self.set_font('Arial', 'B', 12)
        # Background color
        self.set_fill_color(230, 230, 250)
        # Title
        self.cell(0, 6, title, 0, 1, 'L', True)
        # Line break
        self.ln(4)
        
    def print_stats(self, label, value, unit=""):
        self.set_font('Arial', '', 10)
        self.cell(60, 6, label, 0, 0, 'L')
        self.set_font('Arial', 'B', 10)
        self.cell(30, 6, f"{value} {unit}", 0, 1, 'L')
        
    def add_chart(self, chart_path):
        if os.path.exists(chart_path):
            self.image(chart_path, x=10, y=None, w=self.WIDTH - 20)
            self.ln(5)
        
    def print_table(self, headers, data):
        self.set_font('Arial', 'B', 10)
        # Calculer la largeur de chaque colonne
        col_width = self.WIDTH / len(headers)
        
        # Entêtes
        for header in headers:
            self.cell(col_width, 7, header, 1, 0, 'C')
        self.ln()
        
        # Données
        self.set_font('Arial', '', 10)
        for row in data:
            for item in row:
                self.cell(col_width, 6, str(item), 1, 0, 'C')
            self.ln()


def generate_installation_report(installation_data, installation_name, temp, vib, 
                                actual_failure, proba_rf, risque, 
                                pred_1j, pred_7j, pred_30j, rul_days,
                                mtbf, mttr, availability, oee, failure_rate):
    """
    Génère un rapport PDF complet pour une installation
    
    Args:
        installation_data (pd.DataFrame): Données de l'installation
        installation_name (str): Nom de l'installation
        temp (float): Température actuelle
        vib (float): Vibration actuelle
        ... et autres paramètres de métriques
        
    Returns:
        str: Chemin du fichier PDF généré
    """
    # Création d'un objet PDF
    pdf = InstallationReport()
    pdf.alias_nb_pages()
    pdf.add_page()
    
    # Titre de l'installation
    pdf.installation_title(installation_name)
    
    # État actuel
    pdf.section_title("État Actuel")
    pdf.print_stats("Température:", f"{temp:.1f}", "°C")
    pdf.print_stats("Vibration:", f"{vib:.1f}", "mm/s")
    pdf.print_stats("État:", "Panne détectée" if actual_failure == 1 else "Fonctionnement normal")
    pdf.ln(5)
    
    # Analyse prédictive
    pdf.section_title("Analyse Prédictive")
    pdf.print_stats("Probabilité de panne:", f"{proba_rf*100:.1f}", "%")
    pdf.print_stats("Niveau de risque:", risque)
    pdf.print_stats("Prédiction à 1 jour:", f"{pred_1j:.1f}", "%")
    pdf.print_stats("Prédiction à 7 jours:", f"{pred_7j:.1f}", "%")
    pdf.print_stats("Prédiction à 30 jours:", f"{pred_30j:.1f}", "%")
    pdf.print_stats("Durée de vie restante estimée:", f"{rul_days:.1f}", "jours")
    pdf.ln(5)
    
    # KPIs
    pdf.section_title("Indicateurs de Performance")
    pdf.print_stats("MTBF:", f"{mtbf:.1f}", "heures")
    pdf.print_stats("MTTR:", f"{mttr:.1f}", "heures")
    pdf.print_stats("Disponibilité:", f"{availability:.1f}", "%")
    pdf.print_stats("OEE:", f"{oee:.1f}", "%")
    pdf.print_stats("Taux de panne:", f"{failure_rate:.1f}", "%")
    pdf.ln(5)
    
    # Historique des données
    if len(installation_data) > 0:
        pdf.section_title("Historique Récent")
        
        # Créer un tableau avec les données récentes
        recent_data = installation_data.tail(10)[['DATE', 'Température', 'Vibration', 'Panne_Logique']].copy()
        recent_data['DATE'] = recent_data['DATE'].dt.strftime('%Y-%m-%d %H:%M')
        recent_data['État'] = recent_data['Panne_Logique'].map({1: "Panne", 0: "Normal"})
        recent_data = recent_data.drop('Panne_Logique', axis=1)
        
        # Conversion des données pour le tableau PDF
        headers = recent_data.columns.tolist()
        data = recent_data.values.tolist()
        
        # Afficher le tableau
        pdf.print_table(headers, data)
    
    # Enregistrement du PDF
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"rapport_{installation_name}_{timestamp}.pdf"
    pdf.output(filename)
    
    return filename


def export_to_excel(installation_data, installation_name):
    """
    Exporte les données d'une installation en fichier Excel
    
    Args:
        installation_data (pd.DataFrame): Données de l'installation
        installation_name (str): Nom de l'installation
        
    Returns:
        str: Chemin du fichier Excel généré
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"donnees_{installation_name}_{timestamp}.xlsx"
    
    # Créer une copie pour éviter de modifier les données originales
    export_data = installation_data.copy()
    
    # Convertir les colonnes de date en format lisible
    if 'DATE' in export_data.columns:
        export_data['DATE'] = export_data['DATE'].dt.strftime('%Y-%m-%d %H:%M:%S')
    
    # Ajouter une feuille avec des statistiques
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        # Données brutes
        export_data.to_excel(writer, sheet_name='Données brutes', index=False)
        
        # Résumé statistique
        if len(export_data) > 0:
            stats = pd.DataFrame({
                'Métrique': ['Nombre d\'enregistrements', 'Température moyenne (°C)', 
                           'Vibration moyenne (mm/s)', 'Taux de panne (%)',
                           'Premier enregistrement', 'Dernier enregistrement'],
                'Valeur': [
                    len(export_data),
                    export_data['Température'].mean(),
                    export_data['Vibration'].mean(),
                    export_data['Panne_Logique'].mean() * 100,
                    export_data['DATE'].iloc[0] if len(export_data) > 0 else 'N/A',
                    export_data['DATE'].iloc[-1] if len(export_data) > 0 else 'N/A'
                ]
            })
            stats.to_excel(writer, sheet_name='Résumé', index=False)
    
    return filename