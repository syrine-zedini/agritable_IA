import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from typing import List
import sys
import os

# Désactiver les logs verbeux pendant l'évaluation
sys.stdout = open(os.devnull, 'w')
from data_loader import load_all_data, build_purchase_history, build_user_product_matrix, build_master_dataframe
from recommender import build_collaborative_model, get_hybrid_recommendations
sys.stdout = sys.__stdout__

def run_evaluation():
    print("\n" + "="*20)
    print("METRIQUES AVANCEES DU MODELE KNN")
    print("="*20 + "\n")
    
    print("... 1. Separation des donnees (Train/Test Split)...")
    
    # Chargement
    sys.stdout = open(os.devnull, 'w')
    raw_data = load_all_data()
    df_history = build_purchase_history(raw_data)
    df = build_master_dataframe(raw_data)
    all_p = raw_data["products"]["product_id"].unique()
    sys.stdout = sys.__stdout__

    # On ne prend que les utilisateurs ayant acheté au moins 4 produits différents
    user_counts = df_history.groupby('user_id').size()
    test_users = user_counts[user_counts >= 4].index.tolist()
    
    if not test_users:
        print("X Pas assez de donnees pour faire un Train/Test split correct.")
        return

    # On se limite à un nombre représentatif
    test_users = test_users[:100]

    train_data_list = []
    test_data_dict = {}

    # Séparation 80% Entraînement / 20% Test pour l'évaluation Machine Learning
    for uid in df_history['user_id'].unique():
        user_hist = df_history[df_history['user_id'] == uid]
        if uid in test_users:
            # On cache ~25% de ses achats comme "Test"
            test_size = max(1, int(len(user_hist) * 0.25))
            test_items = user_hist.sample(test_size, random_state=42)
            train_items = user_hist.drop(test_items.index)
            
            train_data_list.append(train_items)
            test_data_dict[uid] = test_items['product_id'].tolist()
        else:
            train_data_list.append(user_hist)

    train_history = pd.concat(train_data_list)
    
    print("--- 2. Entrainement exclusif du modele KNN (Scikit-Learn)...")
    sys.stdout = open(os.devnull, 'w')
    matrix, user_idx, product_idx, users, products = build_user_product_matrix(train_history, all_product_ids=all_p)
    knn_model = build_collaborative_model(matrix)
    sys.stdout = sys.__stdout__

    print(f"--- 3. Calcul de {len(test_users)} iterations de Metriques ML Pures...")
    
    precisions = []
    recalls = []
    top_n = 10 # Métrique sur le TOP 10

    for i, uid in enumerate(test_users, 1):
        actual_purchases = test_data_dict[uid]
        
        sys.stdout = open(os.devnull, 'w')
        # On fait nos prédictions Top K
        recos = get_hybrid_recommendations(
            user_id=uid,
            model=knn_model,
            matrix=matrix,
            user_idx=user_idx,
            products=products,
            df=df,
            top_n=top_n
        )
        sys.stdout = sys.__stdout__
        
        # Intersection : combien de produits ont été correctement devinés ?
        hits = len(set(recos) & set(actual_purchases))
        
        # Précision = (Produits devinés) / (Nombre de recommandations qu'on affiche au total)
        precision = hits / len(recos) if len(recos) > 0 else 0
        
        # Rappel = (Produits devinés) / (Nombre d'achats cachés qu'on était censé trouver)
        recall = hits / len(actual_purchases) if len(actual_purchases) > 0 else 0
        
        precisions.append(precision)
        recalls.append(recall)

        if i % 10 == 0:
            print(f"   ... Traitement KNN en cours ({i}/{len(test_users)})")

    # Agrégation des métriques globales (Macro-Averaging)
    avg_precision = np.mean(precisions) * 100
    avg_recall = np.mean(recalls) * 100
    
    # F1-Score (Moyenne Harmonique entre Précision et Rappel)
    if (avg_precision + avg_recall) == 0:
        f1_score = 0
    else:
        f1_score = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)

    print("\n" + "="*60)
    print("RESULTATS DES METRIQUES DU MODELE KNN (Top-10)")
    print("="*60)
    print(f"Precision (Precision@10) : {avg_precision:.2f}%")
    print(f"Rappel (Recall@10)       : {avg_recall:.2f}%")
    print(f"Score F1                : {f1_score:.2f}%")
    print("="*60)
    print("INTERPRETATION TECHNIQUE :")
    print("- Précision : Mesure la *qualité*. Quand l'IA donne 10 produits, combien ")
    print("              étaient réellement désirés par le client en moyenne ?")
    print("- Rappel    : Mesure la *quantité*. Sur tous les futurs achats d'un client, ")
    print("              combien l'IA a-t-elle réussi à couvrir dans ses 10 choix ?")
    print("- Score F1  : Balance équilibrée entre la précision et le rappel.")
    print("============================================================\n")

if __name__ == '__main__':
    run_evaluation()
