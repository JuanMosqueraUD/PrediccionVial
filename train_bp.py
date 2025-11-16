import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Cargar dataset balanceado
df = pd.read_csv("data/model_dataset_balanceado.csv")

# Separar variables
X = df.drop(columns=["accidente"])
y = df["accidente"]

# Codificar categóricas
X = pd.get_dummies(X, drop_first=True)

# Normalizar numéricas
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# Train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Modelo BP (MLPClassifier)
model = MLPClassifier(
    hidden_layer_sizes=(64, 32, 16),
    activation="relu",
    solver="adam",
    max_iter=200
)

model.fit(X_train, y_train)

# Métricas
y_pred = model.predict(X_test)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
