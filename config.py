"""
AgriTable — config.py
Configuration globale du projet IA.
Les valeurs inutiles ont été nettoyées pour un code direct et lisible.
"""

import logging

# Configuration du logging
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger("agritable_ai")

# Chemins des données
DATA_DIR  = "./data"
MODEL_DIR = "./model"

# Paramètres du Modèle IA
KNN_NEIGHBORS = 10
HYBRID_ALPHA  = 0.3
DEFAULT_TOP_N = 10

# Configuration API Serveur
API_HOST = "0.0.0.0"
API_PORT = 8000

logger.info(f"Configuration statique chargée (DATA_DIR={DATA_DIR}, MODEL_DIR={MODEL_DIR})")
