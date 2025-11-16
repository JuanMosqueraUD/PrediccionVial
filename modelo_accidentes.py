import pandas as pd
import numpy as np

# ======================
# CARGAR EL DATASET
# ======================
df = pd.read_csv("data/dataset_entrenamiento_completo.csv")

# Añadimos columna target para ACCIDENTE (todos 1)
df["accidente"] = 1

# ======================
# CREAR NO ACCIDENTES (SINTÉTICOS)
# ======================

# Tomamos ejemplo de distribución de variables numéricas
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

# Creamos un dataset sintético del mismo largo
df_no = pd.DataFrame()

df_no = df.sample(frac=1).reset_index(drop=True)
df_no["accidente"] = 0

# target = 0 para NO accidente
df_no["accidente"] = 0

# ======================
# UNIR DATOS
# ======================
df_full = pd.concat([df, df_no], ignore_index=True)

print("Shape final:", df_full.shape)
print(df_full["accidente"].value_counts())

df_full.to_csv("data/model_dataset_balanceado.csv", index=False)

print("Dataset final guardado como model_dataset_balanceado.csv")
