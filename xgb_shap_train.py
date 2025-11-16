import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
import shap
import joblib
import matplotlib.pyplot as plt

# ========== CARGAR DATOS ==========
df = pd.read_csv("data/model_dataset_balanceado.csv")

# detectar target
target = "accidente"
y = df[target].astype(int)
X = df.drop(columns=[target])

# imputación y limpieza básica
for col in X.columns:
    if X[col].dtype == object:
        X[col] = X[col].fillna("missing").astype(str)
    else:
        X[col] = X[col].fillna(X[col].median())

# one-hot encoding
X = pd.get_dummies(X, drop_first=True)

# normalización
num = X.select_dtypes(include=[np.number]).columns
scaler = MinMaxScaler()
X[num] = scaler.fit_transform(X[num])

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# ========== ENTRENAMIENTO XGBOOST ==========
model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# guardar modelo
joblib.dump(model, "xgb_model.joblib")

# ========== EVALUACIÓN ==========
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("AUC:", roc_auc_score(y_test, y_prob))

# ========== SHAP EXPLICACIONES ==========
explainer = shap.TreeExplainer(model)
sample = X_test.sample(n=1000, random_state=42)
shap_values = explainer.shap_values(sample)

shap.summary_plot(shap_values, sample, show=False)
plt.title("SHAP Summary Plot")
plt.tight_layout()
plt.savefig("shap_summary.png")
