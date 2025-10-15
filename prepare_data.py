import pandas as pd
import os

# Crée le dossier data/ s'il n'existe pas
os.makedirs("data", exist_ok=True)

# URL officielle du dataset complet
url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

print("Téléchargement du dataset complet")
df_iter = pd.read_csv(url, chunksize=50000)
df_50k = next(df_iter)  # prend les 50 000 premières lignes

# Enregistrement local
output_path = "data/creditcard_sample_50k.csv"
df_50k.to_csv(output_path, index=False)
print(f"Dataset sauvegardé : {output_path}")
print(df_50k.shape)