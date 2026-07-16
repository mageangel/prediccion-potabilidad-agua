# -*- coding: utf-8 -*-
"""
================================================================================
PROYECTO FINAL - DIPLOMADO EN INTELIGENCIA ARTIFICIAL
Prediccion de la Potabilidad del Agua
================================================================================
Objetivo: comparar modelos de clasificacion que predigan si una muestra de
agua es potable (1) o no (0) a partir de 9 caracteristicas fisico-quimicas.
Dataset: "Water Quality and Potability" (Kaggle) - water_potability.csv
Ejecucion: celda por celda en Spyder con Ctrl+Enter (separadores #%%).
Autor: Angel
================================================================================
"""

#%% 0. LIBRERIAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
RANDOM_STATE = 42   # semilla fija -> resultados reproducibles


#%% 1. CARGA DE DATOS
df = pd.read_csv("water_potability.csv")
print("Dimensiones:", df.shape)
print(df.head())
print(df.describe())


#%% 2. ANALISIS EXPLORATORIO DE DATOS (EDA)
# Balance de clases: define las metricas a usar (con desbalance, el accuracy
# por si solo no es confiable).
print("\nDistribucion de Potability:")
print(df["Potability"].value_counts(normalize=True).round(3))

plt.figure(figsize=(5, 4))
sns.countplot(x="Potability", hue="Potability", data=df,
              palette=["#c0392b", "#27ae60"], legend=False)
plt.title("Distribucion de clases (0 = no potable, 1 = potable)")
plt.tight_layout(); plt.show()

# Valores faltantes: ph, Sulfate y Trihalomethanes presentan datos ausentes.
print("\nValores faltantes por columna:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Distribuciones y outliers: los boxplots muestran valores atipicos extremos,
# lo que justifica imputar con la MEDIANA (robusta) en lugar de la media.
features = [c for c in df.columns if c != "Potability"]
df[features].hist(bins=30, figsize=(14, 9), color="#3498db", edgecolor="white")
plt.suptitle("Distribucion de cada caracteristica", y=1.02)
plt.tight_layout(); plt.show()

plt.figure(figsize=(14, 8))
for i, col in enumerate(features, 1):
    plt.subplot(3, 3, i)
    sns.boxplot(y=df[col], color="#9b59b6")
    plt.title(col)
plt.suptitle("Boxplots - deteccion de outliers", y=1.02)
plt.tight_layout(); plt.show()

# Correlaciones casi nulas con Potability: anticipa un problema dificil donde
# ningun modelo alcanzara un desempeno cercano al perfecto.
plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Matriz de correlacion")
plt.tight_layout(); plt.show()


#%% 3. PREPROCESAMIENTO (split + pipeline de imputacion y escalado)
# La particion se hace ANTES de imputar/escalar para evitar fuga de datos:
# el imputador y el escalador se ajustan solo con train (dentro del Pipeline).
X = df.drop(columns="Potability")
y = df["Potability"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, " Test:", X_test.shape)

# Mediana: robusta frente a outliers. StandardScaler: las variables estan en
# escalas muy distintas (Solids en miles vs pH 0-14) y la Regresion Logistica
# es sensible a la escala; a los arboles no les afecta.
preprocesador = Pipeline([
    ("imputador", SimpleImputer(strategy="median")),
    ("escalador", StandardScaler())
])


#%% 4. SELECCION DE CARACTERISTICAS
# Informacion mutua: a diferencia de la correlacion de Pearson, captura
# relaciones no lineales entre cada variable y la clase.
X_imp = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X_train),
                     columns=X.columns)
mi = pd.Series(mutual_info_classif(X_imp, y_train, random_state=RANDOM_STATE),
               index=X.columns).sort_values()
mi.plot(kind="barh", color="#e67e22", figsize=(8, 5),
        title="Informacion mutua con Potability")
plt.tight_layout(); plt.show()

# La seleccion final la hace SelectKBest DENTRO de cada pipeline: k (numero de
# variables a conservar) se optimiza por validacion cruzada (6 mejores vs 9).


#%% 5. MODELADO Y AJUSTE DE HIPERPARAMETROS
# Tres familias: lineal (baseline), bagging y boosting. GridSearchCV prueba
# todas las combinaciones de la rejilla con validacion cruzada estratificada
# de 5 folds y optimiza ROC-AUC (mas adecuado que accuracy ante desbalance).
# La sintaxis "clf__C" dirige el hiperparametro al paso "clf" del pipeline.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def crear_pipeline(clasificador):
    return Pipeline([("prep", preprocesador),
                     ("selector", SelectKBest(score_func=mutual_info_classif)),
                     ("clf", clasificador)])

modelos = {
    "Regresion Logistica": {
        "pipe": crear_pipeline(LogisticRegression(max_iter=1000,
                                                  class_weight="balanced",
                                                  random_state=RANDOM_STATE)),
        "params": {"selector__k": [6, 9], "clf__C": [0.1, 1, 10]}
    },
    "Random Forest": {
        "pipe": crear_pipeline(RandomForestClassifier(n_estimators=300,
                                                      class_weight="balanced",
                                                      random_state=RANDOM_STATE)),
        "params": {"selector__k": [6, 9], "clf__max_depth": [None, 10],
                   "clf__min_samples_leaf": [1, 4]}
    },
    "Gradient Boosting": {
        "pipe": crear_pipeline(GradientBoostingClassifier(n_estimators=300,
                                                          random_state=RANDOM_STATE)),
        "params": {"selector__k": [6, 9], "clf__learning_rate": [0.05, 0.1],
                   "clf__max_depth": [2, 3]}
    }
}

mejores = {}
for nombre, cfg in modelos.items():
    print(f"\n>>> Entrenando: {nombre} ...")
    grid = GridSearchCV(cfg["pipe"], cfg["params"], cv=cv,
                        scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    mejores[nombre] = grid.best_estimator_
    print("   Mejores hiperparametros:", grid.best_params_)
    print("   ROC-AUC (CV):", round(grid.best_score_, 4))


#%% 6. EVALUACION Y COMPARACION DE MODELOS
# Ademas del accuracy se reportan precision, recall, F1 y ROC-AUC: en
# potabilidad, un falso positivo (declarar potable un agua contaminada) es un
# riesgo sanitario, asi que no basta con la tasa global de aciertos.
resultados = []
for nombre, modelo in mejores.items():
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]
    resultados.append({"Modelo": nombre,
                       "Accuracy": accuracy_score(y_test, y_pred),
                       "Precision": precision_score(y_test, y_pred),
                       "Recall": recall_score(y_test, y_pred),
                       "F1": f1_score(y_test, y_pred),
                       "ROC-AUC": roc_auc_score(y_test, y_prob)})

tabla = pd.DataFrame(resultados).set_index("Modelo").round(4)
print("\n=== COMPARACION DE MODELOS (conjunto de prueba) ===")
print(tabla)

mejor_nombre = tabla["ROC-AUC"].idxmax()
mejor_modelo = mejores[mejor_nombre]
print(f"\n>>> Mejor modelo segun ROC-AUC: {mejor_nombre}")
print(classification_report(y_test, mejor_modelo.predict(X_test),
                            target_names=["No potable", "Potable"]))

# Matriz de confusion del mejor modelo
cm = confusion_matrix(y_test, mejor_modelo.predict(X_test))
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No potable", "Potable"],
            yticklabels=["No potable", "Potable"])
plt.title(f"Matriz de confusion - {mejor_nombre}")
plt.xlabel("Prediccion"); plt.ylabel("Valor real")
plt.tight_layout(); plt.show()

# Curvas ROC
plt.figure(figsize=(7, 6))
for nombre, modelo in mejores.items():
    fpr, tpr, _ = roc_curve(y_test, modelo.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=f"{nombre} (AUC={tabla.loc[nombre,'ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Azar")
plt.title("Curvas ROC"); plt.xlabel("Tasa de falsos positivos")
plt.ylabel("Tasa de verdaderos positivos"); plt.legend(loc="lower right")
plt.tight_layout(); plt.show()


#%% 7. INTERPRETABILIDAD
# Variables que conservo el selector del mejor pipeline
nombres_sel = X.columns[mejor_modelo.named_steps["selector"].get_support()]
print("Caracteristicas usadas por el mejor modelo:", list(nombres_sel))

# Importancia nativa (arboles) o magnitud de coeficientes (lineal)
clf_final = mejor_modelo.named_steps["clf"]
if hasattr(clf_final, "feature_importances_"):
    imp = pd.Series(clf_final.feature_importances_, index=nombres_sel)
else:
    imp = pd.Series(np.abs(clf_final.coef_[0]), index=nombres_sel)
imp.sort_values().plot(kind="barh", color="#16a085", figsize=(8, 5),
                       title=f"Importancia de caracteristicas - {mejor_nombre}")
plt.tight_layout(); plt.show()
print(imp.sort_values(ascending=False))


#%% 7.2 EXPLICACION DE PREDICCIONES CON SHAP
# SHAP (SHapley Additive exPlanations) asigna a cada variable su contribucion
# exacta sobre cada prediccion, con base en los valores de Shapley de teoria
# de juegos. Complementa la importancia nativa: aquella es GLOBAL (que
# variables usa el modelo en promedio), mientras SHAP es global Y LOCAL
# (permite explicar cada prediccion individual, una por una).
# Requiere instalacion previa:  pip install shap
import shap

# Aplicamos preprocesamiento + seleccion (todos los pasos del pipeline menos
# el clasificador) para obtener los datos tal como los ve el modelo final,
# conservando los nombres de las columnas para los graficos.
prep_y_sel = Pipeline(mejor_modelo.steps[:-1])
X_test_trans = pd.DataFrame(prep_y_sel.transform(X_test), columns=nombres_sel)

# Muestra de 300 observaciones: acelera el calculo sin perder el patron global
X_shap = X_test_trans.sample(n=min(300, len(X_test_trans)),
                             random_state=RANDOM_STATE)

# TreeExplainer: version exacta y eficiente de SHAP para modelos de arboles.
# Si el mejor modelo fuera la Regresion Logistica, se usa LinearExplainer.
if hasattr(clf_final, "feature_importances_"):
    explainer = shap.TreeExplainer(clf_final)
else:
    explainer = shap.LinearExplainer(clf_final, X_test_trans)
shap_values = explainer(X_shap)

# En clasificacion binaria TreeExplainer devuelve la forma
# (muestras, variables, 2 clases); nos quedamos con la clase 1 (Potable).
if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]

# Vision GLOBAL (beeswarm): cada punto es una muestra. La posicion horizontal
# indica cuanto empujo esa variable la prediccion hacia "Potable" (derecha) o
# hacia "No potable" (izquierda); el color, si el valor de la variable era
# alto (rojo) o bajo (azul).
shap.plots.beeswarm(shap_values, show=False)
plt.title(f"Valores SHAP (clase Potable) - {mejor_nombre}")
plt.tight_layout(); plt.show()

# Vision LOCAL (waterfall): descompone UNA prediccion concreta. Parte de la
# probabilidad base (proporcion de potables en los datos, ~0.39) y suma o
# resta la contribucion de cada variable hasta llegar a la probabilidad
# final que el modelo asigno a esa muestra.
shap.plots.waterfall(shap_values[0], show=False)
plt.title("Explicacion SHAP de una prediccion individual")
plt.tight_layout(); plt.show()


#%% 8. RESUMEN FINAL
print("\n" + "=" * 60)
print("RESUMEN DEL PROYECTO")
print("=" * 60)
print(tabla)
print(f"\nModelo seleccionado: {mejor_nombre} (mayor ROC-AUC en prueba).")
print("\nDecisiones metodologicas clave:")
print(" - Split antes de imputar/escalar -> sin fuga de datos.")
print(" - Imputacion por mediana -> robusta frente a outliers.")
print(" - Estandarizacion -> variables en escalas muy distintas.")
print(" - SelectKBest (informacion mutua) con k optimizado por CV.")
print(" - class_weight='balanced' + ROC-AUC -> manejo del desbalance.")
print(" - Validacion cruzada estratificada (5 folds) -> estimacion confiable.")
print(" - Interpretabilidad: importancia nativa (global) + SHAP (global y local).")