# Federated Learning Dashboard

## Description
Ce projet est une application Full Stack qui implémente le concept de Federated Learning (apprentissage fédéré).  
Il permet d'entraîner un modèle de Machine Learning de manière distribuée sans partager les données entre les différents clients.

Le système est composé de :
- Un backend développé avec FastAPI
- Un frontend développé avec React
- Un modèle de Machine Learning basé sur la régression logistique
- Un mécanisme d’agrégation des modèles via Federated Averaging (FedAvg)

---

## Concept

Le Federated Learning est une technique d’apprentissage distribué où :

- Chaque client possède ses propres données
- Le modèle est entraîné localement sur chaque client
- Seuls les paramètres (poids) sont envoyés au serveur central
- Le serveur agrège les modèles pour créer un modèle global

Cela permet de :
- Préserver la confidentialité des données
- Réduire les transferts de données
- Exploiter des données distribuées

---

## Architecture

### Backend (FastAPI)
Le backend gère :
- La simulation de plusieurs clients
- L’entraînement local des modèles
- L’agrégation des modèles (FedAvg)
- Le calcul des métriques (accuracy, loss)

Endpoints principaux :
- POST /train : lance un cycle d'entraînement
- GET /metrics : retourne les métriques (accuracy, loss, rounds)
- POST /reset : réinitialise l'entraînement
- GET /global-model : retourne les paramètres du modèle global

---

### Frontend (React)
Le frontend fournit une interface utilisateur interactive permettant de :
- Lancer l’entraînement
- Visualiser les performances du modèle
- Afficher les métriques en temps réel

Fonctionnalités :
- Tableau de bord avec indicateurs (accuracy, loss, rounds)
- Graphiques d’évolution (accuracy et loss)
- Boutons de contrôle (Start Training, Reset, Auto Training)

---

## Technologies utilisées

### Backend
- Python
- FastAPI
- Scikit-learn
- NumPy

### Frontend
- React.js
- Axios
- Recharts

---

## Fonctionnement

1. Le dataset (Iris) est chargé et réparti entre plusieurs clients
2. Chaque client entraîne un modèle local
3. Les modèles sont envoyés au serveur
4. Le serveur applique Federated Averaging
5. Un modèle global est mis à jour
6. Les métriques sont calculées et envoyées au frontend
7. Le frontend affiche les résultats sous forme de graphiques

---

## Installation et exécution

### Prérequis
- Python 3.x
- Node.js
- npm

---

### Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
