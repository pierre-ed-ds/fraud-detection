# Détection de Fraude Bancaire (TensorFlow + Streamlit)

## Objectif
Ce projet met en œuvre un modèle de détection de fraude sur des transactions bancaires, basé sur un réseau de neurones TensorFlow et une interface Streamlit interactive.

Il s’agit d’une version légère et reproductible du célèbre dataset *creditcard.csv* (Kaggle), limitée à 50 000 lignes pour un déploiement rapide.

Le rendu est disponible à l'adresse suivante : [fraud-detection-app](https://fraud-detection-pierre-ed-ds.streamlit.app/)


## Installation et exécution
```bash
pip install -r requirements.txt
streamlit run fraud_detection.py
```

## Jeu de données
    
Ce ataset provient de transactions bancaires réelles effectuées par des titulaires de cartes de crédit en **septembre 2013**.  
Il est souvent utilisé comme référence dans les projets de **détection de fraude**.

### Structure du jeu de données :

- **V1 à V28** : variables numériques obtenues par une **analyse en composantes principales (PCA)**, appliquée pour anonymiser les données d'origine.  
  Cela signifie que les véritables caractéristiques (comme le type de commerçant, la localisation, etc.) ne sont pas connues, mais ces 28 variables capturent l'essentiel des comportements transactionnels.  
- **Time** : temps écoulé, en **secondes**, depuis la première transaction enregistrée dans le dataset.  
  Cela permet d'étudier la distribution des fraudes au fil du temps.
- **Amount** : montant de la transaction, en **euros**.  
  Il est souvent **standardisé** (normalisé) avant l'entraînement du modèle afin d'éviter les écarts dus à l'échelle des montants.
- **Class** : étiquette de la transaction :  
    - `0` → transaction **normale**  
    - `1` → transaction **frauduleuse**

### Particularités importantes :

- Le dataset est **fortement déséquilibré** : les transactions frauduleuses représentent **moins de 0,2 %** du total.  
  C'est une difficulté typique en apprentissage supervisé, car le modèle doit apprendre à repérer des anomalies rares.
- Le jeu complet contient environ **285 000 transactions** ; dans cette application, nous utilisons un **échantillon de 50 000 lignes** pour des raisons de performance. L'echantillon contient des données jusqu'à 44299 secondes ce qui correspond à un peu plus de 12h apres la première transaction.

### Objectif de l'application :

L'objectif est de **prédire la probabilité qu'une transaction soit frauduleuse** à partir de ses caractéristiques (V1–V28, Amount, etc.), en s'appuyant sur un réseau de neurones entrainé en amont avec TensorFlow sur tout le dataset.
   
## Pipeline de traitement

1. Chargement partiel	Lecture de 50 000 lignes pour accélérer le traitement.
2. Normalisation	StandardScaler sur la variable Amount.
3. Split	80% apprentissage, 20% test, stratifié selon la variable Class.
4. Modélisation	Réseau de neurones fully connected (Keras Sequential).
5. Entraînement	10 epoch, batch_size=64, fonction de perte binary_crossentropy.
6. Évaluation	AUC et courbes d'apprentissage.
7. Interface	Visualisation et simulation de transaction.

## Architecture du réseau de neurones-
- Dense(32)	Fully connected	32 neurones	ReLU	Extraction de patterns non linéaires
- Dropout(0.3)	Régularisation - Réduction du sur-apprentissage
- Dense(16)	Fully connected	16 neurones	ReLU	Raffinement des représentations
- Dense(1)	Sortie	1	Sigmoid	Probabilité de fraude entre 0 et 1

## Choix techniques :
ReLU : activation standard pour modèles denses, stable et peu coûteuse.

Sigmoid : adaptée à la classification binaire (sortie probabiliste).

Dropout 0.3 : évite le surapprentissage sur petit jeu de données.

Binary Crossentropy : fonction de perte cohérente avec la sortie sigmoïde.

AUC : métrique robuste aux déséquilibres de classes.

Test de seuil par minimisation du coût total, en tenant compte d’un coût \(a\) pour une fraude non détectée et de \(b\) pour une fausse alerte, calculé à partir de la matrice de confusion avec `scikit-learn`.

---