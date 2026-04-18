import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

def find_user(search_term, users_df):
    search_term = search_term.strip().lower()
    
    # Recherche par ID exact
    if search_term in users_df['id'].values:
        return users_df[users_df['id'] == search_term].iloc[0]
        
    # Recherche par Email
    if 'email' in users_df.columns:
        email_match = users_df[users_df['email'].fillna('').str.lower() == search_term]
        if not email_match.empty:
            return email_match.iloc[0]
        
    # Recherche par Nom / Prénom (partielle)
    if 'first_name' in users_df.columns and 'last_name' in users_df.columns:
        users_df['full_name'] = (users_df['first_name'].fillna('') + ' ' + users_df['last_name'].fillna('')).str.strip().str.lower()
        name_match = users_df[users_df['full_name'].str.contains(search_term, na=False, regex=False)]
        if not name_match.empty:
            return name_match.iloc[0]
        
    return None

def test_recommendation():
    print("\n" + "*"*20)
    print("--- TEST DE RECOMMANDATION IA ---")
    print("*"*20 + "\n")
    
    # 1. Charger les utilisateurs et commandes pour la recherche
    try:
        users_df = pd.read_csv("data/users.csv", usecols=["id", "first_name", "last_name", "email"])
        orders_df = pd.read_csv("data/orders.csv", usecols=["user_id"])
    except FileNotFoundError:
        print("❌ Erreur: Le(s) fichier(s) CSV (users.csv ou orders.csv) sont introuvables dans data/.")
        return

    # 2. Demander à l'utilisateur de saisir son choix
    search_term = input("> Veuillez entrer l'ID, le Nom, ou l'Email du client à tester : ")
    if not search_term:
        print("Saisie vide, annulation.")
        return

    # 3. Trouver le client
    user = find_user(search_term, users_df)
    
    if user is None:
        print("❌ Client introuvable dans la base de données. Essayez avec l'ID exact ou l'email.")
        return
        
    user_id = user['id']
    first_name = user['first_name'] if pd.notna(user['first_name']) else ""
    last_name = user['last_name'] if pd.notna(user['last_name']) else ""
    email = user['email'] if pd.notna(user['email']) else "Email inconnu"
    
    display_name = f"{first_name} {last_name}".strip()
    if not display_name:
        display_name = email # on utilise l'email si le nom est manquant

    print("\n" + "="*55)
    print(f"👤 CLIENT SÉLECTIONNÉ : {display_name}")
    print(f"📧 EMAIL : {email}")
    print(f"🔑 ID EXACT : {user_id}")
    print("="*55 + "\n")
    
    # 4. Requête API
    try:
        payload = {
            "user_id": user_id,
            "top_n": 5
        }
        print("⏳ Interrogation de l'Intelligence Artificielle...")
        response = requests.post(f"{API_URL}/recommend", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            recos = result['product_ids']
            
            has_orders = (orders_df['user_id'] == user_id).any()
            if not has_orders:
                print(f"\n💡 Ce client n'a pas commandé avant. Voici ce que le système IA lui suggère :\n")
            else:
                print(f"\n✅ VOICI LES {len(recos)} RECOMMANDATIONS POUR {display_name} :\n")
            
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
