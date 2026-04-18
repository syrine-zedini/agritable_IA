"""
AgriTable — models.py
Schémas Pydantic épurés pour la validation des données de l'API.
"""

from pydantic import BaseModel
from typing import List, Optional

class RecommendationRequest(BaseModel):
    user_id: str
    top_n: Optional[int] = 10       # Nombre de recommandations souhaitées
    alpha: Optional[float] = 0.7    # Poids du modèle collaboratif (0 à 1)

class RecommendationResponse(BaseModel):
    user_id: str
    product_ids: List[str]          # Liste ordonnée des UUID de produits recommandés
    nb_results: int                 # Nombre total de résultats renvoyés

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    nb_users_in_model: int
    nb_products_in_model: int
