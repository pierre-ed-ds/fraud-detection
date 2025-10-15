# Détection de Fraude Bancaire (TensorFlow + Streamlit)

## Objectif
Ce projet met en œuvre un modèle de détection de fraude sur des transactions bancaires, basé sur un réseau de neurones TensorFlow et une interface Streamlit interactive.

Il s’agit d’une version légère et reproductible du célèbre dataset *creditcard.csv* (Kaggle), limitée à 10 000 lignes pour un déploiement rapide et un usage éducatif.

---

## Structure du projet
fraud-detection/
│
├── app.py # Application Streamlit
├── requirements.txt # Dépendances
└── README.md # Documentation technique



## Installation et exécution
```bash
pip install -r requirements.txt
streamlit run app.py
```

L’application se lance sur http://localhost:8501.

Jeu de données
Le dataset original contient 284 807 transactions et 30 variables anonymisées (V1 à V28 issues d’une PCA, plus Amount et Time).
La variable cible Class indique 1 pour fraude et 0 pour transaction normale.

Pour des raisons de performance, seule une portion (10 000 lignes) est chargée automatiquement via TensorFlow.

Pipeline de traitement
Étape	Description
1. Chargement partiel	Lecture de 50 000 lignes pour accélérer le traitement.
2. Normalisation	StandardScaler sur la variable Amount.
3. Split	80% apprentissage, 20% test, stratifié selon la variable Class.
4. Modélisation	Réseau de neurones fully connected (Keras Sequential).
5. Entraînement	10 époques, batch_size=64, fonction de perte binary_crossentropy.
6. Évaluation	AUC et courbes d'apprentissage.
7. Interface	Visualisation et simulation de transaction.

Architecture du réseau de neurones
Couche	Type	Taille	Activation	Rôle
Dense(32)	Fully connected	32 neurones	ReLU	Extraction de patterns non linéaires
Dropout(0.3)	Régularisation	-	-	Réduction du sur-apprentissage
Dense(16)	Fully connected	16 neurones	ReLU	Raffinement des représentations
Dense(1)	Sortie	1	Sigmoid	Probabilité de fraude entre 0 et 1

Choix techniques :
ReLU : activation standard pour modèles denses, stable et peu coûteuse.

Sigmoid : adaptée à la classification binaire (sortie probabiliste).

Dropout 0.3 : évite le surapprentissage sur petit jeu de données.

Binary Crossentropy : fonction de perte cohérente avec la sortie sigmoïde.

AUC : métrique robuste aux déséquilibres de classes.

Interface Streamlit
L’application est divisée en plusieurs sections :

Aperçu du dataset (table + histogramme de classes)

Courbes d’entraînement (accuracy / loss)

Simulation de transaction (prédiction d’une ligne saisie)

Évaluation par fichier CSV (analyse batch + histogramme de probabilités)


# Extensions possibles
Utiliser SMOTE ou des poids de classe pour corriger le déséquilibre.

Tester un autoencoder non supervisé pour la détection d’anomalies.

Créer une API FastAPI pour servir le modèle.

Déployer le tableau de bord sur Streamlit Cloud ou Render.


---