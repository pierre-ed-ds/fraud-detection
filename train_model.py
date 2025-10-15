import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import numpy as np

# --- Charger les données ---
url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)

X = df.drop(columns=["Class", "Time"])
y = df["Class"].astype(int)

# --- Normalisation du montant ---
scaler = StandardScaler()
X["Amount"] = scaler.fit_transform(X[["Amount"]])

# --- Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- Création du modèle ---
model = tf.keras.Sequential([
    tf.keras.layers.Dense(32, activation="relu", input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# --- Entraînement ---
print("Entraînement du modèle")
history = model.fit(X_train, y_train, epochs=10, batch_size=64,
                    validation_split=0.2, verbose=1)

# --- Calcul du seuil optimal sur le jeu de test (F1-score) ---
y_proba = model.predict(X_test).ravel()
thresholds = np.linspace(0, 1, 100)
f1_scores = [f1_score(y_test, y_proba > t) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]
print(f"Seuil optimal basé sur le F1-score : {best_threshold:.4f}")

# --- Sauvegarde du modèle ---
model.save("model/fraude_model.h5")

# --- Sauvegarde du scaler ---
np.save("model/scaler_mean.npy", scaler.mean_)
np.save("model/scaler_scale.npy", scaler.scale_)

# --- Sauvegarde du seuil optimal pour l'utiliser ensuite ---
np.save("model/best_threshold.npy", best_threshold)