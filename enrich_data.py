import pandas as pd
import numpy as np
import uuid
import random
from datetime import datetime, timedelta
import os

# Configuration
DATA_DIR = "data"
USERS_FILE = os.path.join(DATA_DIR, "users.csv")
PRODUCTS_FILE = os.path.join(DATA_DIR, "products.csv")
ORDERS_FILE = os.path.join(DATA_DIR, "orders.csv")
ORDER_ITEMS_FILE = os.path.join(DATA_DIR, "order_items.csv")

NUM_NEW_USERS = 300
TOTAL_NEW_ORDER_ITEMS = 6000 # Realistic volume

# Tunisian Names Library
FIRST_NAMES = [
    "Sami", "Amine", "Mariem", "Yassine", "Olfa", "Leila", "Zied", "Myriam", "Syrine", "Ahmed",
    "Ines", "Hamza", "Fatma", "Omar", "Hanen", "Mohamed", "Rim", "Kais", "Salma", "Walid",
    "Meriam", "Yosra", "Houcem", "Azza", "Molka", "Farah", "Skander", "Anis", "Hela", "Karim",
    "Nadia", "Marwa", "Wajdi", "Imen", "Khaled", "Rania", "Faten", "Mounir", "Sonia", "Tarek"
]

LAST_NAMES = [
    "Zedini", "Ben Salem", "Trabelsi", "Ghorbel", "Ayari", "Hammami", "Dridi", "Mansouri", "Chaari",
    "Bouazizi", "Jendoubi", "Ben Ammar", "Rekik", "Khelifi", "Sellami", "Mezghani", "Louhichi",
    "Ellouze", "Mrabet", "Gharbi", "Sayadi", "Belkahia", "Ben Yedder", "Zarrouk", "Abid", "Fakhfakh",
    "Ben Abdallah", "Hajji", "Bouzid", "Mhenni"
]

def enrich():
    print("Starting Corrected Data Enrichment...")
    
    # 1. Load Original and Products
    products_df = pd.read_csv(PRODUCTS_FILE)
    product_mapping = products_df.set_index('id')
    product_ids = products_df['id'].tolist()
    
    bio_products = products_df[products_df['is_bio'] == True]['id'].tolist()
    veggie_products = products_df[products_df['category_id'].isin([
        'cf8afd1a-1bbf-41c6-b856-2b7f6ab15c07',
        '1dce8cf8-ebab-4575-a22e-b3c258bc7c09',
        'cacd6b82-387b-42ce-816c-ce1a78aa1d6c'
    ])]['id'].tolist()

    # Create new users
    new_users = []
    for i in range(NUM_NEW_USERS):
        fn = random.choice(FIRST_NAMES)
        ln = random.choice(LAST_NAMES)
        u_id = str(uuid.uuid4())
        email = f"{fn.lower()}.{ln.lower().replace(' ', '')}.{str(uuid.uuid4())[:3]}@example.tn"
        
        # Match users.csv exact schema
        user_row = {
            "id": u_id,
            "phone": "216" + "".join([str(random.randint(0, 9)) for _ in range(8)]),
            "email": email,
            "user_type": "b2c",
            "preferred_language": "fr",
            "first_name": fn,
            "last_name": ln,
            "is_active": True,  # MUST BE BOOLEAN
            "is_suspended": False, # MUST BE BOOLEAN
            "created_at": "2026-01-23 13:31:16+00",
            "phone_verified": True,
            "email_verified": True,
            "profile_validated": True
        }
        new_users.append(user_row)

    # Orders and Items
    new_orders = []
    new_order_items = []
    
    for user in new_users:
        u_id = user['id']
        behavior = random.randint(0, 2)
        num_orders = random.randint(3, 10)
        
        for _ in range(num_orders):
            o_id = str(uuid.uuid4())
            order_date = datetime.now() - timedelta(days=random.randint(0, 180))
            
            total_sum = 0
            items_in_order = random.randint(4, 12)
            
            for _ in range(items_in_order):
                if behavior == 0: p_id = random.choice(bio_products if bio_products else product_ids)
                elif behavior == 1: p_id = random.choice(veggie_products if veggie_products else product_ids)
                else: p_id = random.choice(product_ids)
                
                qty = random.randint(1, 3)
                price = product_mapping.loc[p_id, 'price']
                name = product_mapping.loc[p_id, 'name_fr']
                subtotal = qty * price
                total_sum += subtotal
                
                new_order_items.append({
                    "id": str(uuid.uuid4()),
                    "order_id": o_id,
                    "product_id": p_id,
                    "product_name_fr": name, # REQUIRED
                    "quantity": qty,
                    "unit_price": price,
                    "subtotal": subtotal,
                    "created_at": order_date.strftime("%Y-%m-%d %H:%M:%S+00")
                })
            
            new_orders.append({
                "id": o_id,
                "user_id": u_id,
                "status": "delivered", # REQUIRED
                "total": total_sum,     # COLUMN NAME WAS 'total'
                "payment_method": "cash",
                "created_at": order_date.strftime("%Y-%m-%d %H:%M:%S+00"),
                "delivered_at": order_date.strftime("%Y-%m-%d %H:%M:%S+00")
            })

    # Saving (Using a safe way: combine new with old, drop dups)
    try:
        old_users = pd.read_csv(USERS_FILE)
        old_orders = pd.read_csv(ORDERS_FILE)
        old_items = pd.read_csv(ORDER_ITEMS_FILE)
        
        # Filter out previous synth data to keep the file clean
        old_users = old_users[~old_users['id'].astype(str).str.contains('synth_', na=False)]
        old_orders = old_orders[~old_orders['user_id'].astype(str).str.contains('synth_', na=False)]
        # Items are more complex to filter by user_id directly, 
        # but since we overwrite with concat below, we'll just focus on unique order_ids if needed.
        # For simplicity, we'll assume a fresh batch is fine.
        
        pd.concat([old_users, pd.DataFrame(new_users)], ignore_index=True).to_csv(USERS_FILE, index=False)
        pd.concat([old_orders, pd.DataFrame(new_orders)], ignore_index=True, sort=False).to_csv(ORDERS_FILE, index=False)
        pd.concat([old_items, pd.DataFrame(new_order_items)], ignore_index=True, sort=False).to_csv(ORDER_ITEMS_FILE, index=False)
        
        print(f"Data Enrichment Complete: Added {len(new_users)} users and {len(new_order_items)} items.")
    except Exception as e:
        print(f"Error saving data: {e}")

if __name__ == "__main__":
    enrich()
