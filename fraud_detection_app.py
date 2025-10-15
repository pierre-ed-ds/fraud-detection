import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import plotly.express as px
import os
import plotly.graph_objects as go

# -----------------------
# CONFIGURATION STREAMLIT
# -----------------------
st.set_page_config(page_title="Détection de Fraude Bancaire", layout="wide")
st.title("Détection de Fraude Bancaire")

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# -----------------------
# CHARGEMENT DU MODÈLE
# -----------------------
MODEL_PATH = "model/fraude_model.h5"
SCALER_MEAN_PATH = "model/scaler_mean.npy"
SCALER_SCALE_PATH = "model/scaler_scale.npy"

@st.cache_resource
def load_model_and_scaler():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = StandardScaler()
    scaler.mean_ = np.load(SCALER_MEAN_PATH)
    scaler.scale_ = np.load(SCALER_SCALE_PATH)
    return model, scaler

model, scaler = load_model_and_scaler()
st.success("Modèle chargé avec succès")

# -----------------------
# CHARGEMENT DU DATASET
# -----------------------
@st.cache_data
def load_data():
    path = "data/creditcard_sample_50k.csv"
    df_iter = pd.read_csv(path)
    return df_iter

# --- Informations sur les variables --- 
with st.expander("Informations sur le dataset"):
    st.write("""
    Ce dataset provient de transactions bancaires réelles effectuées par des titulaires de cartes de crédit en **septembre 2013**.  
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
    """)

dforig = load_data()
df = dforig.copy()
st.subheader("Aperçu du dataset")
st.dataframe(df.head())


    # --- Analyse exploratoire ---
st.subheader("Analyse exploratoire rapide")
col1, col2, col3 = st.columns(3)

# === Graphique 1 : Montant vs Type de transaction ===
df["Amount_log"] = df["Amount"] + 1e-3

with col1:
    fig1 = px.box(
        df, 
        x="Class", 
        y="Amount",
        points="outliers",
        color="Class",
        color_discrete_map={0: "steelblue", 1: "crimson"},
        labels={"Class": "Type de transaction", "Amount": "Montant (€)"},
        title="Répartition des montants",
        subtitle="(zoom sur 95%) pour les transactions normales et frauduleuses"
    )

    fig1.update_yaxes(range=[0, df["Amount"].quantile(0.95)])  # on limite au 95ème percentile
    fig1.update_xaxes(
        tickvals=[0, 1],
        ticktext=["Normale (0)", "Fraude (1)"]
    )
    fig1.update_layout(showlegend=False)

    st.plotly_chart(fig1, use_container_width=True)

# === Graphique 2 : Fraudes au fil du temps ===

with col2:
    df_plot = df.copy()
    df_plot["Time_sec"] = df_plot["Time"]  # secondes depuis le début

    # Histogramme des normales
    hist_normales = go.Histogram(
        x=df_plot[df_plot["Class"]==0]["Time_sec"],
        nbinsx=40,
        name="Normales",
        opacity=0.7,
        marker_color="steelblue",
        hovertemplate="Secondes depuis le début: %{x}<br>Transactions normales: %{y}"
    )

    # Histogramme des fraudes
    hist_fraudes = go.Histogram(
        x=df_plot[df_plot["Class"]==1]["Time_sec"],
        nbinsx=40,
        name="Fraudes",
        opacity=0.9,
        marker_color="crimson",
        hovertemplate="Secondes depuis le début: %{x}<br>Fraudes: %{y}"
    )

    # Créer la figure
    fig = go.Figure(data=[hist_normales, hist_fraudes])
    fig.update_layout(
        title="Distribution temporelle des transactions (en secondes)",
        xaxis_title="Secondes depuis le début",
        yaxis_title="Nombre de transactions",
        barmode="overlay"
    )
    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

with col3:
    df_plot = df.copy()
    df_plot["Time_sec"] = df_plot["Time"]  # secondes depuis le début
    
    # Histogramme des fraudes
    hist_fraudes = go.Histogram(
        x=df_plot[df_plot["Class"]==1]["Time_sec"],
        nbinsx=40,
        name="Fraudes",
        opacity=0.9,
        marker_color="crimson",
        hovertemplate="Secondes depuis le début: %{x}<br>Fraudes: %{y}"
    )

    # Créer la figure
    fig3 = go.Figure(data=[hist_fraudes])
    fig3.update_layout(
        title="Distribution temporelle des fraudes (en secondes)",
        xaxis_title="Secondes depuis le début",
        yaxis_title="Nombre de fraudes",
        barmode="overlay"
    )

    st.plotly_chart(fig3, use_container_width=True)


# -----------------------
# ÉVALUATION RAPIDE
# -----------------------
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score

# --- Préparation des données (tu as déjà fait quelque chose de similaire) ---
X = dforig.drop(columns=["Class", "Time"])
y = dforig["Class"].astype(int)
X_scaled = X.copy()
# attention à la forme quand on applique le scaler : garder une colonne
X_scaled["Amount"] = scaler.transform(X_scaled[["Amount"]])

# --- Probabilités prédites (vector 1D) ---
y_pred_proba = model.predict(X_scaled).ravel()

# --- Affichage AUC (tu avais déjà) ---
auc = roc_auc_score(y, y_pred_proba)
st.metric("AUC global du modèle", round(auc, 4))

st.subheader("Choix des coûts pour le calcul du seuil optimal")

# Sliders pour les coûts
cost_fn = st.number_input("Coût d'une fraude non détectée (Faux Negatif) €", 
                          min_value=0.1, max_value=100.0, value=50.0, step=0.1)
cost_fp = st.number_input("Coût d'une fausse alerte (Faux Positif) €", 
                          min_value=0.1, max_value=100.0, value=1.0, step=0.1)

# Grille de seuils fine
thresholds = np.linspace(0.0, 1.0, 1001)

best_threshold = None
best_cost = np.inf
best_stats = None

# Boucle pour trouver le seuil minimisant le coût total
for t in thresholds:
    y_pred = (y_pred_proba > t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0,1]).ravel()
    total_cost = fp * cost_fp + fn * cost_fn
    if total_cost < best_cost:
        best_cost = total_cost
        best_threshold = t
        best_stats = {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "total_cost": total_cost}

# Metrics au meilleur seuil
y_pred_best = (y_pred_proba > best_threshold).astype(int)
precision = precision_score(y, y_pred_best, zero_division=0)
recall = recall_score(y, y_pred_best, zero_division=0)   # sensibilité
f1 = f1_score(y, y_pred_best, zero_division=0)
tn, fp, fn, tp = confusion_matrix(y, y_pred_best, labels=[0,1]).ravel()

# Affichage clair dans Streamlit
st.success(f"Seuil optimal trouvé : **{best_threshold:.4f}**")
st.write(f"- Coût total attendu sur l'échantillon : **{best_cost:.2f} €**")
st.write(f"- Precision : {precision:.4f} — Recall (sensibilité) : {recall:.4f} — F1 : {f1:.4f}")

# Afficher aussi un petit rappel : coût par erreur et coût moyen par transaction
st.info(f"Coût moyen par transaction au seuil optimal : {best_cost / len(y):.4f} €")



# -----------------------
# TEST TRANSACTION UNIQUE
# -----------------------
st.header("Tester une transaction individuelle")

amount = st.number_input("Montant", value=float(df["Amount"].iloc[0]))
time = st.number_input("Temps (sec)", value=float(df["Time"].iloc[0]))

show_v = st.checkbox("Afficher / Modifier V1–V28")
v_values = []
if show_v:
    cols = st.columns(4)
    for i, col in enumerate(cols):
        for j in range(i, 28, 4):
            v_name = f"V{j+1}"
            v_val = col.number_input(v_name, value=float(df[v_name].iloc[0]))
            v_values.append(v_val)
else:
    v_values = df[[f"V{i}" for i in range(1,29)]].iloc[0].tolist()

input_data = [amount] + v_values
input_data = np.array(input_data).reshape(1, -1)
input_data[:, 0] = scaler.transform(input_data[:, [0]])  # scale amount

if st.button("Estimer cette transaction"):
    proba = model.predict(input_data)[0, 0]
    st.write(f"Probabilité de fraude : **{proba*100:.2f}%**")
    if proba > best_threshold:
        st.warning(f"Probabilité supérieure à {best_threshold*100:.2f}% : transaction suspecte")
    else:
        st.success("Transaction considérée normale")

    # Visualisation
    st.subheader("Position de la transaction test")
    df_plot = df.copy()
    df_plot['Class_label'] = df_plot['Class'].map({0: 'Normal', 1: 'Fraude'})

    # Création de la figure vide
    fig = go.Figure()

    # Trace pour normales
    fig.add_trace(go.Scatter(
        x=df_plot[df_plot['Class']==0]['Amount'],
        y=df_plot[df_plot['Class']==0]['Time'],
        mode='markers',
        name='Normal',
        marker=dict(color='steelblue', opacity=0.5)
    ))

    # Trace pour fraudes
    fig.add_trace(go.Scatter(
        x=df_plot[df_plot['Class']==1]['Amount'],
        y=df_plot[df_plot['Class']==1]['Time'],
        mode='markers',
        name='Fraude',
        marker=dict(color='red', opacity=0.5)
    ))

    # Trace pour la transaction test (toujours au-dessus)
    fig.add_trace(go.Scatter(
        x=[amount],
        y=[time],
        mode='markers',
        name='Transaction test',
        marker=dict(size=10, color='purple', opacity=1)
    ))

    fig.update_layout(
        title="Montant vs Temps",
        xaxis_title="Amount",
        yaxis_title="Time",
        showlegend=True
    )

    st.plotly_chart(fig, use_container_width=True)




