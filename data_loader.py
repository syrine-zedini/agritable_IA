"""
Chargement, préparation, sauvegarde et rechargement des données pour le module IA.
"""

import pandas as pd  
import numpy as np  
from scipy.sparse import csr_matrix, save_npz, load_npz  # Matrice creuse compressée + sauvegarde/chargement
import pickle  # Sérialisation d'objets Python sur le disque
import os  # Interaction avec le système de fichiers (chemins, existence de fichiers)
from typing import Dict, Tuple, List, Any, Optional  # Types pour les annotations de fonctions
from config import logger, DATA_DIR, MODEL_DIR  # Logger et chemins configurés dans config.py


def load_all_data(base_path: str = DATA_DIR) -> pd.DataFrame:
    path = os.path.join(base_path, "MASTER_DATA_REFERENCE.csv")
    if not os.path.exists(path):
        logger.error(f"Fichier Master manquant : {path}")
        raise FileNotFoundError(f"Impossible de trouver MASTER_DATA_REFERENCE.csv")
    
    df = pd.read_csv(path)
    logger.info(f"Fichier Master chargé avec succès ({len(df)} lignes).")
    
    return df

def build_purchase_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construit l'historique d'achat consolidé à partir du Master DF.
    """
    # On ne prend que les lignes avec des commandes > 0
    df_history = df[df["nb_commandes"] > 0].copy()
    
    logger.info(f"Historique construit : {len(df_history)} interactions (user-produit)")
    return df_history


def build_user_product_matrix(df_history: pd.DataFrame, all_product_ids: Optional[np.ndarray] = None) -> Tuple[csr_matrix, Dict[str, int], Dict[str, int], np.ndarray, np.ndarray]:
    """
    Crée la matrice sparse utilisateurs x produits.
    Si all_product_ids est fourni, la matrice inclura tous ces produits en colonnes.
    """
    # Récupère la liste unique des utilisateurs présents dans l'historique
    users = df_history["user_id"].unique()

    # Utilise les produits fournis en paramètre, sinon ceux de l'historique uniquement
    if all_product_ids is not None:
        products = all_product_ids
    else:
        products = df_history["product_id"].unique()

    # Crée un dictionnaire {user_id: index_ligne} pour la matrice
    user_idx    = {uid: i for i, uid in enumerate(users)}
    # Crée un dictionnaire {product_id: index_colonne} pour la matrice
    product_idx = {pid: i for i, pid in enumerate(products)}

    # Filtre l'historique pour exclure les produits absents du dictionnaire product_idx
    mask = df_history["product_id"].isin(product_idx)
    df_filtered = df_history[mask]

    # Convertit les user_id en indices de lignes pour la matrice
    rows = df_filtered["user_id"].map(user_idx).values
    # Convertit les product_id en indices de colonnes pour la matrice
    cols = df_filtered["product_id"].map(product_idx).values
    # Valeur = nb_commandes pour chaque interaction (fréquence d'achat)
    vals = df_filtered["nb_commandes"].values

    # Construit la matrice sparse au format CSR (efficace pour les calculs)
    matrix = csr_matrix((vals, (rows, cols)), shape=(len(users), len(products)))

    # === METRIQUES DE LA MATRICE ===
    possible_interactions = matrix.shape[0] * matrix.shape[1]
    actual_interactions = matrix.nnz
    sparsity = 100.0 * (1.0 - (actual_interactions / possible_interactions)) if possible_interactions > 0 else 100.0
    
    logger.info(f"📊 METRICS | Matrice créée : {matrix.shape[0]} Users x {matrix.shape[1]} Products")
    logger.info(f"📊 METRICS | Densité : {actual_interactions} transactions réelles. Taux de sparsité: {sparsity:.2f}%")

    return matrix, user_idx, product_idx, users, products


def build_master_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retourne directement la Master DataFrame déjà consolidée.
    """
    logger.info(f"Master DF récupérée : {len(df)} lignes.")
    return df


def save_model_data(
    matrix: csr_matrix,
    user_idx: Dict[str, int],
    product_idx: Dict[str, int],
    users: np.ndarray,
    products: np.ndarray,
    df: pd.DataFrame,
    save_dir: str = MODEL_DIR
):
    """
    Sauvegarde la matrice et la Master DF sur le disque.
    """
    # Crée le répertoire de sauvegarde s'il n'existe pas déjà
    os.makedirs(save_dir, exist_ok=True)

    # Sauvegarde la matrice sparse au format .npz (format compressé efficace)
    save_npz(os.path.join(save_dir, "user_product_matrix.npz"), matrix)

    # Sauvegarde les dictionnaires d'index et les tableaux dans un seul fichier pickle
    with open(os.path.join(save_dir, "indices.pkl"), "wb") as f:
        pickle.dump({
            "user_idx": user_idx,       # Dictionnaire {user_id: index_ligne}
            "product_idx": product_idx, # Dictionnaire {product_id: index_colonne}
            "users": users,             # Tableau des user_id dans l'ordre de la matrice
            "products": products        # Tableau des product_id dans l'ordre de la matrice
        }, f)

    # Sauvegarde la Master DataFrame en pickle pour préserver les types de colonnes
    df.to_pickle(os.path.join(save_dir, "master_df.pkl"))
    
    # Également exporté en CSV pour la référence utilisateur et Power BI
    df.to_csv(os.path.join(DATA_DIR, "MASTER_DATA_REFERENCE.csv"), index=False)

    logger.info(f"Modèle et Master DF sauvegardés dans {save_dir}/")  # Confirmation de la sauvegarde


def load_model_data(save_dir: str = MODEL_DIR) -> Tuple:
    """
    Charge les données du modèle et la Master DF depuis le disque.
    """
    try:
        # Recharge la matrice sparse depuis le fichier .npz
        matrix = load_npz(os.path.join(save_dir, "user_product_matrix.npz"))

        # Recharge les dictionnaires d'index depuis le fichier pickle
        with open(os.path.join(save_dir, "indices.pkl"), "rb") as f:
            indices = pickle.load(f)

        # Recharge la Master DataFrame depuis le fichier pickle
        df = pd.read_pickle(os.path.join(save_dir, "master_df.pkl"))

        logger.info(f"Modèle et Master DF chargés depuis {save_dir}/")  # Confirmation du chargement
        # Retourne tous les éléments nécessaires au moteur de recommandation
        return matrix, indices["user_idx"], indices["product_idx"], indices["users"], indices["products"], df
    except Exception as e:
        logger.error(f"Erreur lors du chargement des données : {e}")  # Log l'erreur rencontrée
        raise  # Propage l'exception pour ne pas masquer le problème


if __name__ == "__main__":
    try:
        # Charge le dataset MASTER 
        df = load_all_data()

        # Étape 1 : Récupérer la Master DataFrame 
        # build_master_dataframe(df) est gardé pour la cohérence des logs
        df = build_master_dataframe(df)

        # Étape 2 : Construit l'historique d'achat pour la matrice
        df_history = build_purchase_history(df)
        
        # Récupère tous les product_id du catalogue pour aligner les colonnes de la matrice
        all_p = df["product_id"].unique()
        
        # Construit la matrice sparse alignée sur le catalogue complet
        m, u_idx, p_idx, usrs, prods = build_user_product_matrix(df_history, all_product_ids=all_p)

        # Étape 3 : Sauvegarde la matrice, les index et la Master DF sur le disque
        save_model_data(m, u_idx, p_idx, usrs, prods, df)

        # Étape 4 : Évaluation automatique de la performance
        from evaluate_model import run_evaluation
        run_evaluation()

    except Exception as e:
        # Log une erreur critique si le pipeline entier échoue
        logger.critical(f"Échec du pipeline de données : {e}")