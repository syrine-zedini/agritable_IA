"""
AgriTable — recommender.py
Moteur IA hybride : filtrage collaboratif (KNN) + filtrage par contenu.
Optimisé avec NumPy pour la performance.
"""

import numpy as np
import pandas as pd
import pickle
import os
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from typing import List, Dict, Optional, Tuple
from config import logger, HYBRID_ALPHA, MODEL_DIR, KNN_NEIGHBORS
from data_loader import load_model_data

def build_collaborative_model(matrix: csr_matrix) -> NearestNeighbors:
    """
    Entraîne le modèle KNN sur la matrice utilisateurs × produits.
    """
    model = NearestNeighbors(
        n_neighbors=KNN_NEIGHBORS,
        metric="cosine",
        algorithm="brute"
    )
    model.fit(matrix)
    logger.info(f"Modèle KNN entraîné avec {KNN_NEIGHBORS} voisins.")
    return model

def save_knn_model(model: NearestNeighbors, path: str = os.path.join(MODEL_DIR, "knn_model.pkl")):
    """Sauvegarde le modèle KNN avec Pickle."""
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Modèle KNN sauvegardé : {path}")

def load_knn_model(path: str = os.path.join(MODEL_DIR, "knn_model.pkl")) -> NearestNeighbors:
    """Charge le modèle KNN depuis le disque."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Modèle KNN chargé : {path}")
    return model

def get_collaborative_scores(
    user_id: str, 
    model: NearestNeighbors, 
    matrix: csr_matrix, 
    user_idx: Dict[str, int]
) -> np.ndarray:
    """
    Calcule les scores collaboratifs pour tous les produits via KNN.
    Retourne un vecteur NumPy de scores de dimension (nb_produits,).
    """
    nb_products = matrix.shape[1]
    u = user_idx.get(user_id)
    
    if u is None:
        return np.zeros(nb_products)

    user_vector = matrix[u].reshape(1, -1)
    distances, indices = model.kneighbors(user_vector, n_neighbors=KNN_NEIGHBORS)

    # Similarités (1 - distance cosinus)
    similarities = 1 - distances[0]
    
    # Agrégation des produits achetés par les voisins
    neighbor_matrix = matrix[indices[0]]
    # On pondère chaque ligne (voisin) par sa similarité
    weighted_matrix = neighbor_matrix.multiply(similarities[:, np.newaxis])
    
    # Somme des colonnes pour obtenir le score final par produit
    scores = np.array(weighted_matrix.sum(axis=0)).flatten()
    
    # Mettre à zéro les produits déjà achetés
    already_bought = matrix[u].toarray().flatten() > 0
    scores[already_bought] = 0
    
    return scores

def get_content_scores(user_id: str, matrix: csr_matrix, user_idx: Dict[str, int], products: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """
    Calcule les scores basés sur le contenu (features produits).
    Utilise la distance cosinus entre le profil utilisateur et les produits du catalogue.
    """
    nb_products = matrix.shape[1]
    u = user_idx.get(user_id)
    
    if u is None:
        return np.zeros(nb_products)

    # Récupérer les indices des produits achetés par cet utilisateur
    bought_indices = matrix[u].nonzero()[1]
    if len(bought_indices) == 0:
        return np.zeros(nb_products)

    # On récupère les features uniques par produit
    df_catalog = df.drop_duplicates(subset="product_id")
    
    # CRITIQUE : Aligner les features sur l'ordre exact de la matrice (tableau 'products')
    df_catalog = df_catalog.set_index("product_id").reindex(products).reset_index()
    
    # On ajoute un fort poids aux catégories via One-Hot Encoding pour booster le modèle
    if "category_name" in df_catalog.columns:
        df_catalog = pd.get_dummies(df_catalog, columns=["category_name"])
        cat_cols = [col for col in df_catalog.columns if col.startswith("category_name_")]
    else:
        cat_cols = []
        
    feature_cols = ["is_bio_num", "price_norm", "discount_norm"] + cat_cols
    product_features = df_catalog[feature_cols].fillna(0).to_numpy(dtype=np.float64)

    # Profil moyen de l'utilisateur
    user_profile = product_features[bought_indices].mean(axis=0)

    # Similarité cosinus vectorisée
    dot_products = np.dot(product_features, user_profile)
    norms = np.linalg.norm(product_features, axis=1) * np.linalg.norm(user_profile) + 1e-9
    scores = dot_products / norms

    # Mettre à zéro produits déjà achetés
    scores[bought_indices] = 0
    
    return scores

def get_popular_products(df: pd.DataFrame, top_n: int = 10) -> List[str]:
    """
    Retourne les produits les plus populaires depuis la Master DF.
    """
    df_catalog = df.drop_duplicates(subset="product_id")
    if "popularity_score" in df_catalog.columns:
        popular = df_catalog.sort_values(by="popularity_score", ascending=False).head(top_n)
    else:
        popular = df_catalog.head(top_n)
        
    return [str(pid) for pid in popular["product_id"].values]

def get_hybrid_recommendations(
    user_id: str,
    model: NearestNeighbors,
    matrix: csr_matrix,
    user_idx: Dict[str, int],
    products: np.ndarray,
    df: pd.DataFrame,
    top_n: int = 10,
    alpha: float = HYBRID_ALPHA
) -> List[str]:
    """
    Combine les scores collaboratifs et de contenu en utilisant la Master DF.
    """
    if user_id not in user_idx:
        logger.info(f"Utilisateur inconnu [{user_id}] -> Appel du fallback produits populaires")
        return get_popular_products(df, top_n=top_n)

    # Calcul des scores
    s_collab = get_collaborative_scores(user_id, model, matrix, user_idx)
    s_content = get_content_scores(user_id, matrix, user_idx, products, df)

    # Normalisation
    def normalize(v):
        v_min, v_max = v.min(), v.max()
        if v_max > v_min:
            return (v - v_min) / (v_max - v_min)
        return v

    s_collab_n = normalize(s_collab)
    s_content_n = normalize(s_content)

    # Combinaison
    hybrid_scores = alpha * s_collab_n + (1 - alpha) * s_content_n

    # Top N
    top_indices = np.argsort(hybrid_scores)[-top_n:][::-1]
    top_indices = [idx for idx in top_indices if hybrid_scores[idx] > 0]
    
    recos = [str(products[i]) for i in top_indices]
    
    # Fallback si 0 recommandations
    if not recos:
        logger.info(f"Historique insuffisant pour {user_id} -> Appel du fallback produits populaires")
        return get_popular_products(df, top_n=top_n)
        
    return recos

if __name__ == "__main__":
    # Test rapide
    try:
        matrix, user_idx, product_idx, users, products, _ = load_model_data()
        knn = load_knn_model()
        from data_loader import load_all_data, build_product_features
        feats = build_product_features(load_all_data())
        
        test_uid = list(user_idx.keys())[0]
        recos = get_hybrid_recommendations(test_uid, knn, matrix, user_idx, product_idx, products, feats)
        print(f"Recommandations pour {test_uid}: {recos}")
    except Exception as e:
        print(f"Erreur test : {e}")
