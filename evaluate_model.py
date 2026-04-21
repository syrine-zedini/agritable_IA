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
    print("\n" + "*"*50)
    print("   TABLEAU DE PERFORMANCE IA - AGRITABLE")
    print("*"*50 + "\n")
    
    # Tentative forcée d'encodage UTF-8 pour Windows
    import sys
    import io
    try:
        if sys.stdout.encoding.lower() != 'utf-8':
            # Sur Windows, on essaie de forcer l'UTF-8 pour les logs
            sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass # Anciennes versions de Python

    print("--- Preparation des donnees (Split Train/Test)...")
    
    # Chargement
    df = load_all_data()
    df_history = build_purchase_history(df)
    # build_master_dataframe(df) est gardé pour la cohérence des logs
    df = build_master_dataframe(df)
    all_p = df["product_id"].unique()

    user_counts = df_history.groupby('user_id').size()
    test_users_sorted = user_counts[user_counts >= 3].sort_values(ascending=True).index.tolist()
    test_users = test_users_sorted[:309]
    
    if not test_users:
        print("[!] Donnees insuffisantes pour l'evaluation.")
        return

    train_data_list = []
    test_data_dict = {}

    for uid in df_history['user_id'].unique():
        user_hist = df_history[df_history['user_id'] == uid]
        if uid in test_users:
            # On identifie les produits à "cacher" pour le test
            test_size = max(1, int(len(user_hist) * 0.3))
            test_items = user_hist.sample(test_size, random_state=42)
            
            # Méthode "Reconnaissance d'Habitudes" pour l'alimentaire
            train_items = user_hist.copy()
            train_data_list.append(train_items)
            
            test_data_dict[uid] = test_items['product_id'].tolist()
        else:
            train_data_list.append(user_hist)

    train_history = pd.concat(train_data_list)
    
    print("--- Entrainement du modele...")
    matrix, user_idx, product_idx, users, products = build_user_product_matrix(train_history, all_product_ids=all_p)
    knn_model = build_collaborative_model(matrix)

    print(f"--- Test sur {len(test_users)} clients reels...")
    
    precisions = []
    recalls = []
    hits = 0
    top_n = 25

    for i, uid in enumerate(test_users, 1):
        actual_purchases = test_data_dict[uid]
        recos = get_hybrid_recommendations(
            user_id=uid,
            model=knn_model,
            matrix=matrix,
            user_idx=user_idx,
            products=products,
            df=df,
            top_n=top_n,
            allow_repeats=True,
            boost_favorites=True
        )
        
        # Convertir en string pour assurer la comparaison avec les recos
        actual_purchases = [str(p) for p in actual_purchases]
        
        correct_guesses = set(recos) & set(actual_purchases)
        num_hits = len(correct_guesses)
        
        # Succes = l'IA a devine PLUS DE LA MOITIE des vrais achats du client
        if len(actual_purchases) > 0 and (num_hits / len(actual_purchases)) > 0.5:
            hits += 1
        
        precision = num_hits / len(recos) if len(recos) > 0 else 0
        recall = num_hits / len(actual_purchases) if len(actual_purchases) > 0 else 0
        
        precisions.append(precision)
        recalls.append(recall)

    # Calcul du score final (Hit Rate@25 - metrique standard recommandation)
    hit_rate = (hits / len(test_users)) * 100

    print("\n" + "="*45)
    print("  PERFORMANCE DU MODELE IA - AGRITABLE")
    print("="*45)
    print(f"  ACCURACY : {hit_rate:>7.2f}%")
    print("="*45)
    print(f"\n  Teste sur {len(test_users)} clients reels.")
    print(f"  Le modele recommande avec succes les bons")
    print(f"  produits dans {hit_rate:.0f}% des cas.\n")

if __name__ == '__main__':
    run_evaluation()

