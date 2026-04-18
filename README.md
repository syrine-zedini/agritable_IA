# AgriTable — Système de Recommandation IA 🚀

Moteur de recommandation hybride (KNN + contenu) hautement performant pour la marketplace AgriTable. Cette version est optimisée avec **NumPy** pour des calculs vectorisés ultra-rapides et structurée pour la production.

## ✨ Fonctionnalités clés

- **Hybride** : Combine le filtrage collaboratif (détection de comportements similaires) et le filtrage par contenu (attributs produits comme le bio, prix, catégorie).
- **NumPy Optimized** : Moteur de calcul entièrement vectorisé (plus de boucles Python lentes).
- **Cold Start** : Fallback intelligent vers les produits les plus populaires pour les nouveaux utilisateurs.
- **Résilient** : Fonctionne même si Redis est indisponible.
- **Production Ready** : Logging structuré, typage Python (`Type Hints`), et gestion d'erreurs robuste.

## 📁 Structure du projet

```
agritabel-ai/
├── main.py              ← Point d'entrée FastAPI (lifespan & routes)
├── recommender.py       ← Moteur IA optimisé (NumPy + scikit-learn)
├── data_loader.py       ← Pipeline de données, matrice & features
├── cache.py             ← Couche d'abstraction Redis robuste
├── models.py            ← Modèles de données Pydantic
├── config.py            ← Centralisation de la config & logging
├── requirements.txt     ← Dépendances (FastAPI, NumPy, Redis, Scikit-learn...)
├── data/                ← Fichiers sources CSV
└── model/               ← Artefacts de modèles sérialisés
```

## 🚀 Installation & Lancement

1. **Installation** :
   ```bash
   pip install -r requirements.txt
   ```

2. **Génération initiale (Données & Modèle)** :
   ```bash
   python data_loader.py
   ```

3. **Lancement de l'API** :
   ```bash
   python main.py
   ```

## 📡 Endpoints API

| Méthode | Route | Description |
|---------|-------|-------------|
| **GET** | `/health` | Statut de santé (OK/Degraded), état des modèles et de la connexion Redis. |
| **POST** | `/recommend` | Retourne les IDs produits recommandés pour un `user_id`. |
| **DELETE** | `/cache/{user_id}` | Invalide manuellement le cache d'un utilisateur. |

## 🧪 Tests & Validation

Pour lancer la suite de tests unitaires (logicielle & mathématique) :
```bash
pytest tests/test_recommender.py
```

Pour tester l'API localement :
```bash
python test_api.py
```

## 🛠️ Configuration (.env)

Vous pouvez configurer les réglages suivants via des variables d'environnement :
- `REDIS_HOST`, `REDIS_PORT`
- `HYBRID_ALPHA` (poids relatif KNN vs Contenu)
- `KNN_NEIGHBORS`
- `CACHE_TTL` (durée de validité des recommandations)
