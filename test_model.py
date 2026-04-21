import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"



def test_recommendation():
    print("\n" + "*"*20)
    print("--- TEST DE RECOMMANDATION IA ---")
    print("*"*20 + "\n")
    
    # 1. Charger le dataset MASTER pour la recherche
    try:
        master_df = pd.read_csv("data/MASTER_DATA_REFERENCE.csv")
        # On garde une liste unique d'utilisateurs
        users_lookup = master_df.drop_duplicates(subset=['user_id'])
    except FileNotFoundError:
        print("❌ Erreur: Le fichier MASTER_DATA_REFERENCE.csv est introuvable dans data/.")
        return

    # 2. Demander à l'utilisateur de saisir son choix
    search_term = input("> Veuillez entrer l'ID ou le Nom d'utilisateur (username) à tester : ")
    if not search_term:
        print("Saisie vide, annulation.")
        return

    # 3. Trouver le client
    search_term = search_term.strip().lower()
    user_match = users_lookup[
        (users_lookup['user_id'].str.lower() == search_term) | 
        (users_lookup['username'].fillna('').str.lower().str.contains(search_term, regex=False))
    ]
    
    if user_match.empty:
        print("❌ Client introuvable dans le dataset MASTER. Désolé !")
        return
        
    user = user_match.iloc[0]
    user_id = user['user_id']
    username = user['username'] if pd.notna(user['username']) else "Inconnu"
    
    print("\n" + "="*55)
    print(f"👤 CLIENT SÉLECTIONNÉ : {username}")
    print(f"🔑 ID EXACT : {user_id}")
    print("="*55 + "\n")
    
    # 4. Requête API
    try:
        payload = {
            "user_id": user_id,
            "top_n": 8
        }
        print("⏳ Interrogation de l'Intelligence Artificielle...")
        response = requests.post(f"{API_URL}/recommend", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            recos = result['product_ids']
            
            user_master_data = master_df[master_df['user_id'] == user_id]
            has_orders = (user_master_data['nb_commandes'] > 0).any()
            
            if not has_orders:
                print(f"\n💡 Ce client n'a pas commandé avant. Voici ce que le système IA lui suggère :\n")
            else:
                print(f"\n✅ VOICI LES {len(recos)} RECOMMANDATIONS POUR {username} :\n")
            
            # Charger le dataframe produits pour afficher les infos
            df_products = pd.read_pickle("model/master_df.pkl")
            
            for i, pid in enumerate(recos, 1):
                p_info = df_products[df_products['product_id'] == pid].iloc[0]
                prod_name = p_info['product_name_fr']
                category = p_info['category_name']
                
                print(f"  {i}. [PROD] {prod_name}")
                print(f"     Category : {category}")
                print(f"     Prod ID  : [{pid}]\n")
                
            print("="*55 + "\n")
        else:
            print(f"❌ Erreur API : {response.status_code} - {response.text}")

    except Exception as e:
        print(f"❌ Erreur de connexion au serveur : {e}")
        print("Assurez-vous que le serveur a bien été lancé avec la commande 'python -m uvicorn main:app --reload'")

if __name__ == "__main__":
    test_recommendation()
