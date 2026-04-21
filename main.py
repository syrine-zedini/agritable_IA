"""
AgriTable — main.py
Point d'entrée FastAPI épuré. Lance le serveur de recommandation IA.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import pandas as pd

from models import RecommendationRequest, RecommendationResponse, HealthResponse
from config import logger, DATA_DIR, MODEL_DIR, DEFAULT_TOP_N, HYBRID_ALPHA, API_HOST, API_PORT
from recommender import load_knn_model, get_hybrid_recommendations, build_collaborative_model, save_knn_model
from data_loader import (
    load_all_data, build_purchase_history,
    build_user_product_matrix, build_master_dataframe,
    save_model_data, load_model_data
)

# ─────────────────────────────────────────────
# ÉTAT GLOBAL
# ─────────────────────────────────────────────

state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestion du cycle de vie de l'application : initialisation de l'IA en mémoire.
    """
    logger.info("Démarrage de l'API AgriTable IA...")

    try:
        # 1. Chargement ou Construction de la Master DataFrame et de la Matrice
        master_df_path = os.path.join(MODEL_DIR, "master_df.pkl")
        if os.path.exists(master_df_path):
            matrix, user_idx, product_idx, users, products, df = load_model_data(MODEL_DIR)
        else:
            logger.info("Données absentes. Construction de la Data initiale...")
            df = load_all_data(DATA_DIR)
            df = build_master_dataframe(df)
            df_history = build_purchase_history(df)
            # On prend tous les produits uniques du Master DF pour aligner la matrice
            all_p = df["product_id"].unique()
            matrix, user_idx, product_idx, users, products = build_user_product_matrix(df_history, all_product_ids=all_p)
            save_model_data(matrix, user_idx, product_idx, users, products, df, MODEL_DIR)

        # 2. Chargement ou Entraînement du Modèle KNN
        knn_path = os.path.join(MODEL_DIR, "knn_model.pkl")
        if os.path.exists(knn_path):
            model = load_knn_model(knn_path)
        else:
            logger.info("Entraînement du modèle KNN...")
            model = build_collaborative_model(matrix)
            save_knn_model(model, knn_path)

        # 3. Stockage en mémoire pour des réponses fulgurantes
        state.update({
            "matrix": matrix,
            "user_idx": user_idx,
            "product_idx": product_idx,
            "users": users,
            "products": products,
            "model": model,
            "df": df
        })
        logger.info(f"API prête. Base de données IA chargée avec succès.")

    except Exception as e:
        logger.critical(f"Erreur fatale au démarrage : {e}")

    yield
    logger.info("Arrêt de l'API.")


# Initialisation de l'application FastAPI
app = FastAPI(
    title="AgriTable — API Recommandation IA",
    description="Système de recommandation épuré et ultra-rapide pour AgriTable",
    version="2.0.0",
    lifespan=lifespan
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Erreur serveur API : {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"message": "Erreur interne de calcul."})

@app.get("/health", response_model=HealthResponse)
def health():
    """Vérifie l'état de santé du moteur de recommandation."""
    model_loaded = "model" in state
    return HealthResponse(
        status="ok" if model_loaded else "erreur",
        model_loaded=model_loaded,
        nb_users_in_model=len(state.get("user_idx", {})),
        nb_products_in_model=len(state.get("product_idx", {})),
    )

@app.post("/recommend", response_model=RecommendationResponse)
def recommend(req: RecommendationRequest):
    """
    Retourne la meilleure sélection de produits pour un utilisateur via le modèle Hybride.
    """
    if "model" not in state:
        raise HTTPException(status_code=503, detail="L'IA n'est pas encore chargée en mémoire")

    try:
        top_n = req.top_n or DEFAULT_TOP_N
        alpha = req.alpha or HYBRID_ALPHA
        
        recos = get_hybrid_recommendations(
            user_id=req.user_id,
            model=state["model"],
            matrix=state["matrix"],
            user_idx=state["user_idx"],
            products=state["products"],
            df=state["df"],
            top_n=top_n,
            alpha=alpha
        )

        logger.info(f"✨ [RECO] User: {req.user_id} | {len(recos)} products returned")
        logger.info(f"   IDs: {recos[:3]}...") # Log des 3 premiers pour vérification

        return RecommendationResponse(
            user_id=req.user_id,
            product_ids=recos,
            nb_results=len(recos)
        )
    except Exception as e:
        logger.error(f"Erreur de recommandation critique pour {req.user_id} : {e}")
        raise HTTPException(status_code=500, detail="Échec du traitement IA")

@app.post("/reload")
def reload_model():
    """
    Recharge les données depuis MASTER_DATA_REFERENCE.csv et réentraîne le modèle KNN.
    Permet de prendre en compte les nouvelles commandes immédiatement.
    """
    try:
        logger.info("Rechargement manuel du modèle demandé...")
        
        # 1. Charger directement depuis le CSV de référence (mis à jour par Node.js)
        master_csv_path = os.path.join(DATA_DIR, "MASTER_DATA_REFERENCE.csv")
        if not os.path.exists(master_csv_path):
            raise HTTPException(status_code=404, detail="MASTER_DATA_REFERENCE.csv introuvable")
            
        df = pd.read_csv(master_csv_path)
        
        # 2. Construire la matrice de recommandation à partir du CSV
        # On ne garde que les lignes avec des commandes
        df_history = df[df["nb_commandes"] > 0].copy()
        
        # On récupère tous les IDs de produits uniques pour aligner la matrice
        all_p = df["product_id"].unique()
        
        matrix, user_idx, product_idx, users, products = build_user_product_matrix(df_history, all_product_ids=all_p)
        
        # 3. Réentraîner le modèle KNN
        model = build_collaborative_model(matrix)
        
        # 4. Mettre à jour l'état global
        state.update({
            "matrix": matrix,
            "user_idx": user_idx,
            "product_idx": product_idx,
            "users": users,
            "products": products,
            "model": model,
            "df": df
        })
        
        # 5. Sauvegarder sur le disque pour persistance
        save_model_data(matrix, user_idx, product_idx, users, products, df, MODEL_DIR)
        knn_path = os.path.join(MODEL_DIR, "knn_model.pkl")
        save_knn_model(model, knn_path)
        
        logger.info("Modèle IA rechargé et réentraîné avec succès.")
        return {"message": "Modèle rechargé avec succès", "nb_users": len(users)}
        
    except Exception as e:
        logger.error(f"Erreur lors du rechargement : {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)
