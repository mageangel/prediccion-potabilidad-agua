# 💧 Predicción de Potabilidad del Agua

Modelo de clasificación binaria que predice si una muestra de agua es **potable (1)** o **no potable (0)** a partir de 9 características físico-químicas (pH, dureza, sólidos disueltos, cloraminas, sulfatos, conductividad, carbono orgánico, trihalometanos y turbidez).

> 🎓 Proyecto final del **Diplomado en Inteligencia Artificial — Universidad Autónoma de Querétaro** (120 h), sustentado ante jurado.

## 📊 Dataset

[Water Quality and Potability (Kaggle)](https://www.kaggle.com/datasets/adityakadiwal/water-potability) — 3.276 muestras. Descargar `water_potability.csv` y colocarlo junto al script.

## 🔬 Metodología

- **EDA:** distribución de clases (dataset desbalanceado ~61/39), valores faltantes en `ph`, `Sulfate` y `Trihalomethanes`, detección de outliers y matriz de correlación.
- **Preprocesamiento sin fuga de datos:** el split (80/20 estratificado) se hace *antes* de imputar y escalar; imputación por **mediana** (robusta a outliers) y `StandardScaler`, todo dentro de un `Pipeline` de scikit-learn.
- **Selección de variables:** `SelectKBest` con **información mutua** (captura relaciones no lineales), con `k` optimizado por validación cruzada.
- **Modelado:** comparación de **Regresión Logística**, **Random Forest** y **Gradient Boosting**, con `GridSearchCV` (validación cruzada estratificada de 5 folds, optimizando ROC-AUC).
- **Evaluación:** accuracy, precisión, recall, F1 y ROC-AUC; matriz de confusión y curvas ROC. Se prioriza ROC-AUC por el desbalance de clases y el riesgo sanitario de los falsos positivos.
- **Interpretabilidad:** importancia nativa de variables + **SHAP** (beeswarm global y waterfall local para explicar predicciones individuales).

## 🏆 Resultados

El mejor modelo fue **Random Forest** (ROC-AUC ≈ 0.66 en prueba). Las correlaciones casi nulas entre las variables y el target hacen de este un problema intrínsecamente difícil; el análisis SHAP muestra que `ph`, `Sulfate` y `Hardness` son las variables con mayor contribución.

## ▶️ Ejecución

```bash
pip install -r requirements.txt
python potabilidad_agua.py
```

El script usa separadores `#%%`, así que también puede ejecutarse celda por celda en Spyder, VS Code o Jupyter.

## 🛠️ Stack

Python · pandas · NumPy · scikit-learn · SHAP · matplotlib · seaborn

---

👤 **Angel David Ortega Jaimes** — [LinkedIn](https://www.linkedin.com/in/angel-ortega-3899a52b4/) · [GitHub](https://github.com/mageangel)
