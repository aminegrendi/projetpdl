# Pricing Intelligence System

> Système de veille tarifaire et recommandation de prix par apprentissage automatique.  
> Belhassen IT Solution & Training — PFE 2026

---

## Vue d'ensemble

Ce projet scrape les prix de produits informatiques sur le marché tunisien (Tunisianet, Mytek, Smartech),
entraîne un modèle de prédiction de prix, détecte les anomalies tarifaires et génère des recommandations
de prix optimales selon une stratégie compétitive.

---

## Structure du projet

```
pricing_intelligence/
├── main.py                  # Point d'entrée — menu interactif ou pipeline automatique
├── requirements.txt
│
├── scraper/
│   └── scraper.py           # PriceScraper — moteur de scraping multi-sources
│
├── ml/
│   └── models.py            # PricePredictionModel · AnomalyDetector · PricingRecommender
│
├── api/
│   └── app.py               # API REST FastAPI — 10 endpoints
│
├── alerts/
│   └── alert_system.py      # PriceAlertSystem — alertes compétitivité + SMTP
│
├── templates/
│   └── index.html           # Dashboard web — 9 sections
│
├── static/
│   ├── css/main.css         # Design system — IBM Plex · dark mode
│   └── js/
│       ├── data.js          # Données réelles marché
│       └── app.js           # Logique dashboard · Chart.js
│
├── config/
│   └── settings.json        # Cibles scraping · sélecteurs CSS · paramètres ML
│
├── data/
│   └── raw_prices.csv       # Données scrapées
│
├── models/                  # Modèles ML sérialisés (*.pkl)
└── logs/
    └── pricing_system.log
```

---

## Installation

```bash
# 1. Cloner / extraire le projet
cd pricing_intelligence

# 2. Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

---

## Utilisation

### Menu interactif
```bash
python main.py
```

### Pipeline automatique complet
```bash
python main.py auto
```

### Dashboard web
Ouvrir `templates/index.html` dans un navigateur.  
Ou lancer un serveur local :
```bash
python -m http.server 8080
# → http://localhost:8080/templates/index.html
```

### API REST
```bash
uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
# Documentation interactive : http://localhost:8000/docs
```

---

## API — Endpoints principaux

| Méthode | Endpoint      | Description                                 |
|---------|---------------|---------------------------------------------|
| GET     | `/`           | Info système                                |
| GET     | `/health`     | État de santé                               |
| POST    | `/scrape`     | Scraper une URL cible                       |
| POST    | `/refresh`    | Re-scraper toutes les cibles configurées    |
| POST    | `/train`      | Entraîner le modèle RandomForest            |
| POST    | `/predict`    | Prédire un prix depuis des features         |
| POST    | `/anomalies`  | Détecter les anomalies de prix              |
| POST    | `/recommend`  | Recommander un prix optimal                 |
| POST    | `/alerts`     | Vérifier la compétitivité de nos prix       |
| GET     | `/stats`      | Statistiques globales du dataset            |
| GET     | `/products`   | Liste des produits disponibles              |

---

## Configuration — `config/settings.json`

```jsonc
{
  "targets": [
    { "url": "https://www.tunisianet.com.tn/702-ordinateur-portable",
      "source": "tunisianet", "max_items": 8 }
  ],
  "selectors": {
    "tunisianet": {
      "name":  ["h1", "h1.product-title", "[itemprop='name']"],
      "price": ["[itemprop='price']", ".current-price", ".price"]
    }
  },
  "delay": 2,
  "snapshots_per_target": 3,
  "alert_threshold": 0.10,
  "margin_target": 0.20
}
```

---

## Modèles ML

| Classe                | Algorithme         | Rôle                                      |
|-----------------------|--------------------|-------------------------------------------|
| `PricePredictionModel`| RandomForest (100) | Prédire le prix futur (features temporels)|
| `AnomalyDetector`     | IsolationForest    | Détecter les prix anormaux par produit    |
| `PricingRecommender`  | Rule-based         | Recommander un prix optimal (marge 20%)   |

---

## Phases PFE (mail encadrante)

- **Phase 1** — Documents de synthèse : état de l'art pricing + étude de marché  
- **Phase 2** — Comparaison 3 outils pricing (Prisync, Wiser, Competera) + stratégie open data  
- **Phase 3** — Validation modèles + démarrage travail effectif  

Prochaine réunion : **25-05-2026 à 18h00**

---

## Stack technique

- **Scraping** : `requests` + `BeautifulSoup4`  
- **ML** : `scikit-learn` (RandomForest, IsolationForest, StandardScaler)  
- **API** : `FastAPI` + `Uvicorn` + `Pydantic v2`  
- **Dashboard** : HTML5 + CSS3 + Chart.js (vanilla JS — sans framework)  
- **Stockage** : CSV (défaut) · MongoDB (optionnel)  
- **Alertes** : Email SMTP + export CSV  
