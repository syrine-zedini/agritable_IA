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


def load_all_data(base_path: str = DATA_DIR) -> Dict[str, pd.DataFrame]:
    """
    Charge les fichiers CSV depuis le répertoire de données.
    """

    def safe_read(filename: str, usecols: List[str]) -> pd.DataFrame:
        # Construit le chemin complet vers le fichier CSV
        path = os.path.join(base_path, filename)
        # Vérifie que le fichier existe avant de tenter de le lire
        if not os.path.exists(path):
            logger.error(f"Fichier manquant : {path}")  # Log l'erreur si le fichier est absent
            raise FileNotFoundError(f"Impossible de trouver {filename}")  # Arrête l'exécution
        return pd.read_csv(path, usecols=usecols)  # Lit uniquement les colonnes nécessaires

    try:
        # Chargement des utilisateurs avec uniquement les colonnes utiles
        df_users = safe_read("users.csv", [
            "id", "user_type", "preferred_language",
            "is_active", "is_suspended", "created_at",
            "first_name", "last_name"
        ])
        # Garde uniquement les utilisateurs actifs et non suspendus
        df_users = df_users[(df_users["is_active"] == True) & (df_users["is_suspended"] == False)]
        # Renomme "id" en "user_id" pour la cohérence des jointures
        df_users = df_users.rename(columns={"id": "user_id"})
        # Crée la colonne "username" en concaténant prénom et nom (les NaN sont remplacés par "")
        df_users["username"] = (df_users["first_name"].fillna("") + " " + df_users["last_name"].fillna("")).str.strip()

        # Chargement des produits avec uniquement les colonnes utiles
        df_products = safe_read("products.csv", [
            "id", "category_id", "sku", "name_fr",
            "price", "is_bio", "is_active", "is_available",
            "is_featured", "popularity_score", "discount"
        ])
        # Garde uniquement les produits actifs et disponibles à la vente
        df_products = df_products[(df_products["is_active"] == True) & (df_products["is_available"] == True)]
        # Renomme "id" en "product_id" pour la cohérence des jointures
        df_products = df_products.rename(columns={"id": "product_id"})

        # Chargement des catégories avec uniquement les colonnes utiles
        df_categories = safe_read("categories.csv", [
            "id", "slug", "name_fr", "parent_id", "is_active"
        ])
        # Renomme "id" en "category_id" pour la cohérence des jointures
        df_categories = df_categories.rename(columns={"id": "category_id"})

        # Chargement des commandes avec uniquement les colonnes utiles
        df_orders = safe_read("orders.csv", [
            "id", "user_id", "status", "total",
            "payment_method", "created_at", "delivered_at"
        ])
        # Garde uniquement les commandes effectivement livrées
        df_orders = df_orders[df_orders["status"] == "delivered"]
        # Renomme "id" en "order_id" pour la cohérence des jointures
        df_orders = df_orders.rename(columns={"id": "order_id"})

        # Chargement des lignes de commande (détail produit par commande)
        df_items = safe_read("order_items.csv", [
            "id", "order_id", "product_id", "product_name_fr",
            "quantity", "unit_price", "subtotal", "created_at"
        ])

        # Chargement des couffins (paniers pré-composés) avec uniquement les colonnes utiles
        df_couffins = safe_read("couffins.csv", [
            "id", "name_fr", "total_price", "is_active",
            "is_available", "stock_quantity", "discount"
        ])
        # Garde uniquement les couffins actifs
        df_couffins = df_couffins[df_couffins["is_active"] == True]

        logger.info("Données CSV chargées avec succès.")  # Confirmation que tout s'est bien passé
        # Retourne un dictionnaire nommé pour accéder facilement à chaque DataFrame
        return {
            "users": df_users,
            "products": df_products,
            "categories": df_categories,
            "orders": df_orders,
            "items": df_items,
        }
    except Exception as e:
        logger.error(f"Erreur lors du chargement des données : {e}")  # Log l'erreur rencontrée
        raise  # Propage l'exception pour ne pas masquer le problème


def build_purchase_history(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Construit l'historique d'achat consolidé.
    """
    # Extrait uniquement les colonnes nécessaires des commandes
    df_orders = data["orders"][["order_id", "user_id"]]
    # Extrait uniquement les colonnes nécessaires des lignes de commande
    df_items  = data["items"][["order_id", "product_id", "quantity", "subtotal"]]

    # Jointure pour associer chaque ligne de commande à son utilisateur
    df_history = df_items.merge(df_orders, on="order_id", how="inner")
    # Agrège par paire (utilisateur, produit) pour consolider les achats multiples
    df_history = (
        df_history
        .groupby(["user_id", "product_id"], as_index=False)
        .agg(
            nb_commandes=("order_id", "count"),       # Nombre total de commandes contenant ce produit
            quantite_totale=("quantity", "sum"),       # Quantité totale achetée de ce produit
            total_depense=("subtotal", "sum")          # Montant total dépensé sur ce produit
        )
    )

    logger.info(f"Historique construit : {len(df_history)} interactions (user-produit)")  # Trace le nombre d'interactions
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
    # Valeur = 1 pour chaque interaction (achat binaire : acheté ou non)
    vals = np.ones(len(df_filtered))

    # Construit la matrice sparse au format CSR (efficace pour les calculs)
    matrix = csr_matrix((vals, (rows, cols)), shape=(len(users), len(products)))

    # === METRIQUES DE LA MATRICE ===
    possible_interactions = matrix.shape[0] * matrix.shape[1]
    actual_interactions = matrix.nnz
    sparsity = 100.0 * (1.0 - (actual_interactions / possible_interactions)) if possible_interactions > 0 else 100.0
    
    logger.info(f"📊 METRICS | Matrice créée : {matrix.shape[0]} Users x {matrix.shape[1]} Products")
    logger.info(f"📊 METRICS | Densité : {actual_interactions} transactions réelles. Taux de sparsité: {sparsity:.2f}%")

    return matrix, user_idx, product_idx, users, products


def build_master_dataframe(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Construit la "Master DataFrame" (df) regroupant toutes les données.
    Une ligne = Une interaction utilisateur-produit, enrichie avec les métadonnées.
    Inclut aussi les produits jamais achetés (via outer join).
    """
    # Construit l'historique d'achat agrégé par (user, produit)
    df_history = build_purchase_history(data)
    df_products = data["products"]  # Catalogue complet des produits
    df_users = data["users"]  # Données des utilisateurs
    # Extrait uniquement l'id et le nom de la catégorie, renommé pour clarté
    df_categories = data["categories"][["category_id", "name_fr"]].rename(columns={"name_fr": "category_name"})

    # Enrichit chaque produit avec le nom de sa catégorie (left pour garder tous les produits)
    df_p = df_products.merge(df_categories, on="category_id", how="left")

    # Fusionne l'historique avec les produits (outer pour garder même les produits jamais achetés)
    df = df_history.merge(df_p, on="product_id", how="outer")

    # Ajoute les métadonnées utilisateur à chaque ligne (left pour garder toutes les lignes)
    df = df.merge(df_users, on="user_id", how="left")

    # Remplace les NaN des commandes par 0 (produits jamais achetés) et force le type entier
    df["nb_commandes"] = df["nb_commandes"].fillna(0).astype(int)
    # Remplace les NaN des quantités par 0 et force le type float
    df["quantite_totale"] = df["quantite_totale"].fillna(0).astype(float)
    # Remplace les NaN des dépenses par 0 et force le type float
    df["total_depense"] = df["total_depense"].fillna(0).astype(float)
    # Convertit le booléen is_bio en entier (0/1) pour les calculs du modèle
    df["is_bio_num"] = df["is_bio"].fillna(False).astype(int)

    # Récupère le prix minimum et maximum pour normaliser les prix entre 0 et 1
    p_min, p_max = df["price"].min(), df["price"].max()
    # Normalise les prix entre 0 et 1 (+ 1e-9 pour éviter la division par zéro)
    df["price_norm"] = (df["price"] - p_min) / (p_max - p_min + 1e-9)
    # Normalise la remise de pourcentage (0-100) en décimal (0.0-1.0)
    df["discount_norm"] = df["discount"].fillna(0) / 100.0

    # Renomme name_fr en product_name_fr pour plus de clarté
    df = df.rename(columns={"name_fr": "product_name_fr"})

    # Sélectionne uniquement les 13 colonnes finales utiles au modèle
    final_cols = [
        "user_id", "username", "product_id", "product_name_fr",
        "category_name", "nb_commandes", "quantite_totale", "total_depense",
        "is_bio_num", "price_norm", "discount_norm", "popularity_score", "user_type"
    ]
    df = df[final_cols]  # Supprime toutes les colonnes non listées

    # === METRIQUES DE LA MASTER DF ===
    nb_users_df = df["user_id"].nunique()
    nb_prods_df = df["product_id"].nunique()
    logger.info(f"📊 METRICS | Master DF finalisée : {len(df)} lignes ({nb_users_df} acheteurs uniques, {nb_prods_df} produits listés).")
    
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
        # Charge tous les fichiers CSV bruts depuis le répertoire de données
        raw_data = load_all_data()

        # Étape 1 : Construit la Master DataFrame enrichie avec toutes les métadonnées
        df = build_master_dataframe(raw_data)

        # Étape 2 : Construit l'historique d'achat pour la matrice
        df_history = build_purchase_history(raw_data)
        # Récupère tous les product_id du catalogue actif pour aligner les colonnes de la matrice
        all_p = raw_data["products"]["product_id"].values
        # Construit la matrice sparse alignée sur le catalogue complet
        m, u_idx, p_idx, usrs, prods = build_user_product_matrix(df_history, all_product_ids=all_p)

        # Étape 3 : Sauvegarde la matrice, les index et la Master DF sur le disque
        save_model_data(m, u_idx, p_idx, usrs, prods, df)

    except Exception as e:
        # Log une erreur critique si le pipeline entier échoue
        logger.critical(f"Échec du pipeline de données : {e}")