
import pandas as pd
import numpy as np
import joblib
import boto3
import io

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# 1. Generacion de datos simulados de transacciones bancarias
# Aproximadamente el 90% son normales y el 10% fraudulentas.

X_bank, y_bank = make_classification(
    n_samples=1000,
    n_features=8,
    weights=[0.90, 0.10],
    random_state=42
)

# Division de datos: 80% entrenamiento y 20% prueba.
# Stratify conserva la proporcion de las clases.

X_train, X_test, y_train, y_test = train_test_split(
    X_bank,
    y_bank,
    test_size=0.20,
    random_state=42,
    stratify=y_bank
)

# Estandarizacion de las caracteristicas mediante z-score.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. Definicion de hiperparametros para GridSearchCV.

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [3, 5, 8],
    'criterion': ['gini', 'entropy']
}

# Modelo Random Forest con balanceo de clases.

rf_base = RandomForestClassifier(
    random_state=42,
    class_weight='balanced'
)

# Validacion cruzada de 5 particiones.
# Se utiliza ROC-AUC para seleccionar el mejor modelo.

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)

print("Entrenando y optimizando el modelo...")

grid_search.fit(X_train_scaled, y_train)

# Obtener el mejor modelo encontrado.

best_rf = grid_search.best_estimator_

# 3. Evaluacion con datos de prueba.

y_pred_final = best_rf.predict(X_test_scaled)
y_proba_final = best_rf.predict_proba(X_test_scaled)[:, 1]

print("\n=== PIPELINE COMPLETO DE CLASIFICACION EN UBUNTU EC2 ===")

print("\nMejores Hiperparametros Encontrados:")
print(grid_search.best_params_)

print(f"\nROC-AUC promedio de validacion cruzada: {grid_search.best_score_:.4f}")

print("\nMatriz de Confusion:")
print(confusion_matrix(y_test, y_pred_final))

print("\nReporte de Clasificacion Completo:")
print(classification_report(
    y_test,
    y_pred_final,
    target_names=['Normal (0)', 'Fraude (1)']
))

print(f"Metrica ROC-AUC Score: {roc_auc_score(y_test, y_proba_final):.4f}")

# 4. Serializacion del modelo y escalador.

joblib.dump(best_rf, 'modelo_fraude_opt.pkl')
joblib.dump(scaler, 'scaler_fraude.pkl')

print("\nModelo y escalador guardados exitosamente como archivos .pkl.")
