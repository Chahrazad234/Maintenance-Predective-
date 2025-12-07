import os
from twilio.rest import Client

def send_sms_alert(to_number, message):
    """
    Envoie une alerte SMS via Twilio
    
    Args:
        to_number (str): Numéro de téléphone du destinataire (format: +33612345678)
        message (str): Contenu du message à envoyer
        
    Returns:
        bool: True si l'envoi a réussi, False sinon
    """
    try:
        # Récupération des identifiants depuis les variables d'environnement
        account_sid = os.environ.get('TWILIO_ACCOUNT_SID')
        auth_token = os.environ.get('TWILIO_AUTH_TOKEN')
        from_number = os.environ.get('TWILIO_PHONE_NUMBER')
        
        # Vérification des identifiants
        if not all([account_sid, auth_token, from_number]):
            print("Erreur: Identifiants Twilio manquants")
            return False
            
        # Initialisation du client Twilio
        client = Client(account_sid, auth_token)
        
        # Envoi du message
        message = client.messages.create(
            body=message,
            from_=from_number,
            to=to_number
        )
        
        print(f"SMS envoyé avec succès. SID: {message.sid}")
        return True
        
    except Exception as e:
        print(f"Erreur lors de l'envoi du SMS: {str(e)}")
        return False

def send_email_alert(to_email, subject, content):
    """
    Fonction pour envoyer des alertes par email
    À implémenter avec un service d'envoi d'emails (SMTP, SendGrid, etc.)
    """
    # Cette fonction est un placeholder, à implémenter selon les besoins
    print(f"Email envoyé à {to_email} avec le sujet: {subject}")
    return True