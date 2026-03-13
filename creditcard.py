"""
fraud_detection_svm.py
======================
Pipeline completo de detección de fraude en tarjetas de crédito usando SVM.
Dataset esperado: creditcard.csv (Kaggle Credit Card Fraud Detection)
Columnas: Time, V1-V28 (PCA), Amount, Class (0=legítimo, 1=fraude)
"""

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score, RocCurveDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
import os
import sys

warnings.filterwarnings('ignore')

OUTPUT_LOG = "creditcard_output.txt"

class Tee:
    """Escribe simultáneamente en stdout y en un archivo."""
    def __init__(self, filepath):
        self._file = open(filepath, 'w', encoding='utf-8')
        self._stdout = sys.stdout
    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)
    def flush(self):
        self._stdout.flush()
        self._file.flush()
    def close(self):
        self._file.close()
        sys.stdout = self._stdout

# ──────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL
# ──────────────────────────────────────────────
DATASET_PATH  = "creditcard.csv"   # Ajusta la ruta si es necesario
MODEL_PATH    = "svm_fraud_model.pkl"
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
SAMPLING_STRATEGY = "undersample"  # opciones: "undersample" | "oversample" | "none"

# ──────────────────────────────────────────────
# 1. CARGA Y EXPLORACIÓN DE DATOS
# ──────────────────────────────────────────────
def load_and_explore(path: str) -> pd.DataFrame:
    print("=" * 60)
    print("  CARGA Y EXPLORACIÓN DEL DATASET")
    print("=" * 60)

    df = pd.read_csv(path)

    print(f"\nShape: {df.shape}")
    print(f"\nDistribución de clases:")
    counts = df['Class'].value_counts()
    for cls, count in counts.items():
        label = "Fraude" if cls == 1 else "Legítimo"
        pct   = count / len(df) * 100
        print(f"  Clase {cls} ({label:8s}): {count:6d}  ({pct:.3f}%)")

    print(f"\nValores nulos: {df.isnull().sum().sum()}")
    print(f"\nEstadísticas de Amount:")
    print(df['Amount'].describe().to_string())
    return df


# ──────────────────────────────────────────────
# 2. PREPROCESAMIENTO
# ──────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """
    - Elimina la columna Time (no aporta señal directa)
    - Escala Amount (las V1-V28 ya están normalizadas por PCA)
    - Separa features / target
    """
    df = df.copy()
    df.drop(columns=['Time'], inplace=True)

    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])

    X = df.drop(columns=['Class']).values
    y = df['Class'].values
    return X, y


# ──────────────────────────────────────────────
# 3. MANEJO DEL DESBALANCE
# ──────────────────────────────────────────────
def balance_dataset(X_train, y_train, strategy: str):
    """
    undersample : reduce la clase mayoritaria al tamaño de la minoritaria
    oversample  : duplica (con reemplazo) la clase minoritaria
    none        : usa class_weight='balanced' en el SVM (recomendado para datasets grandes)
    """
    if strategy == "none":
        print(f"\n[Balance] Usando class_weight='balanced' en SVM — sin resampling.")
        return X_train, y_train

    X_df = pd.DataFrame(X_train)
    y_s  = pd.Series(y_train, name='Class')
    data = pd.concat([X_df, y_s], axis=1)

    legit  = data[data['Class'] == 0]
    fraud  = data[data['Class'] == 1]

    if strategy == "undersample":
        legit_sampled = resample(legit, n_samples=len(fraud),
                                 random_state=RANDOM_STATE)
        balanced = pd.concat([legit_sampled, fraud])
        print(f"\n[Balance] Undersampling → {len(balanced)} muestras "
              f"({len(fraud)} fraude / {len(legit_sampled)} legítimo)")

    elif strategy == "oversample":
        fraud_sampled = resample(fraud, n_samples=len(legit),
                                 replace=True, random_state=RANDOM_STATE)
        balanced = pd.concat([legit, fraud_sampled])
        print(f"\n[Balance] Oversampling → {len(balanced)} muestras "
              f"({len(fraud_sampled)} fraude / {len(legit)} legítimo)")

    balanced = balanced.sample(frac=1, random_state=RANDOM_STATE)
    X_bal = balanced.drop(columns=['Class']).values
    y_bal = balanced['Class'].values
    return X_bal, y_bal


# ──────────────────────────────────────────────
# 4. CONSTRUCCIÓN Y ENTRENAMIENTO DEL MODELO
# ──────────────────────────────────────────────
def build_and_train(X_train, y_train, sampling_strategy: str):
    """
    Pipeline: StandardScaler (por si se usa oversampling sin escalar) + SVC
    Hiperparámetros clave:
      kernel  = 'rbf'   → captura relaciones no lineales
      C       = 1.0     → penalización por mal clasificación (mayor C = menos margen)
      gamma   = 'scale' → 1/(n_features * X.var())
      class_weight      → compensa desbalance si no se hace resampling
    """
    print("\n" + "=" * 60)
    print("  ENTRENAMIENTO DEL MODELO SVM")
    print("=" * 60)

    cw = 'balanced' if sampling_strategy == "none" else None

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            class_weight=cw,
            probability=True,      # necesario para predict_proba / ROC-AUC
            random_state=RANDOM_STATE,
            cache_size=500          # MB — acelera entrenamiento
        ))
    ])

    print(f"\nEntrenando SVM (kernel=rbf, C=1.0, gamma=scale, class_weight={cw})...")
    print("(Puede tardar varios minutos en el dataset completo — considera un subset para pruebas)")
    pipeline.fit(X_train, y_train)
    print("✓ Entrenamiento completado.")
    return pipeline


# ──────────────────────────────────────────────
# 5. EVALUACIÓN
# ──────────────────────────────────────────────
def evaluate(model, X_test, y_test):
    print("\n" + "=" * 60)
    print("  EVALUACIÓN DEL MODELO")
    print("=" * 60)

    y_pred      = model.predict(X_test)
    y_proba     = model.predict_proba(X_test)[:, 1]

    roc_auc  = roc_auc_score(y_test, y_proba)
    avg_prec = average_precision_score(y_test, y_proba)

    print(f"\nROC-AUC Score         : {roc_auc:.4f}")
    print(f"Average Precision (AP): {avg_prec:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Legítimo (0)', 'Fraude (1)']))

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"\nMatriz de Confusión:")
    print(f"  Verdaderos Negativos (TN) : {tn:5d}  — legítimos clasificados correctamente")
    print(f"  Falsos Positivos    (FP) : {fp:5d}  — legítimos marcados como fraude")
    print(f"  Falsos Negativos    (FN) : {fn:5d}  — fraudes NO detectados  ← crítico")
    print(f"  Verdaderos Positivos (TP) : {tp:5d}  — fraudes detectados correctamente")

    return y_pred, y_proba, roc_auc, cm


# ──────────────────────────────────────────────
# 6. VISUALIZACIONES
# ──────────────────────────────────────────────
def plot_results(y_test, y_pred, y_proba, cm):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("SVM — Detección de Fraude en Tarjetas de Crédito", fontsize=14, fontweight='bold')

    # ── Matriz de confusión ──
    ax = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Legítimo', 'Fraude'],
                yticklabels=['Legítimo', 'Fraude'])
    ax.set_title("Matriz de Confusión")
    ax.set_ylabel("Real")
    ax.set_xlabel("Predicho")

    # ── Curva ROC ──
    ax = axes[1]
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax, color='steelblue')
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_title("Curva ROC")
    ax.legend(loc='lower right')

    # ── Curva Precision-Recall ──
    ax = axes[2]
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    ax.plot(recall, precision, color='darkorange', lw=2,
            label=f'AP = {ap:.3f}')
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Curva Precision-Recall")
    ax.legend()
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig("svm_fraud_results.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("\n✓ Gráficas guardadas en svm_fraud_results.png")


# ──────────────────────────────────────────────
# 7. VALIDACIÓN CRUZADA (OPCIONAL)
# ──────────────────────────────────────────────
def cross_validate_model(model, X, y, n_splits=5):
    print("\n" + "=" * 60)
    print("  VALIDACIÓN CRUZADA ESTRATIFICADA")
    print("=" * 60)
    cv  = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    print(f"\nROC-AUC por fold: {[f'{s:.4f}' for s in scores]}")
    print(f"Media  : {scores.mean():.4f}")
    print(f"Std Dev: {scores.std():.4f}")


# ──────────────────────────────────────────────
# 8. INFERENCIA / USO EN PRODUCCIÓN
# ──────────────────────────────────────────────
def predict_transaction(model, transaction: dict, threshold: float = 0.5) -> dict:
    """
    Recibe un dict con los features de una transacción y retorna la predicción.
    En producción, ajusta threshold según el costo de FP vs FN en tu negocio.
    """
    feature_order = [f'V{i}' for i in range(1, 29)] + ['Amount']
    values = np.array([[transaction[f] for f in feature_order]])

    proba = model.predict_proba(values)[0][1]
    label = 1 if proba >= threshold else 0

    return {
        "prediccion"  : "FRAUDE" if label == 1 else "LEGÍTIMA",
        "probabilidad": round(float(proba), 4),
        "threshold"   : threshold,
        "accion"      : "BLOQUEAR" if label == 1 else "APROBAR"
    }


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    # 1. Carga
    df = load_and_explore(DATASET_PATH)

    # 2. Preprocesamiento
    X, y = preprocess(df)

    # 3. Split estratificado (preserva proporción de fraudes)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")

    # 4. Balanceo
    X_train_bal, y_train_bal = balance_dataset(X_train, y_train, SAMPLING_STRATEGY)

    # 5. Entrenamiento
    model = build_and_train(X_train_bal, y_train_bal, SAMPLING_STRATEGY)

    # 6. Evaluación
    y_pred, y_proba, roc_auc, cm = evaluate(model, X_test, y_test)

    # 7. Visualizaciones
    plot_results(y_test, y_pred, y_proba, cm)

    # 8. Guardar modelo
    joblib.dump(model, MODEL_PATH)
    print(f"\n✓ Modelo guardado en: {MODEL_PATH}")

    # 9. Ejemplo de inferencia en producción
    print("\n" + "=" * 60)
    print("  EJEMPLO DE INFERENCIA EN PRODUCCIÓN")
    print("=" * 60)
    sample_transaction = {f'V{i}': np.random.randn() for i in range(1, 29)}
    sample_transaction['Amount'] = 150.0
    result = predict_transaction(model, sample_transaction, threshold=0.5)
    print(f"\nTransacción de ejemplo: {result}")

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETADO")
    print(f"  ROC-AUC Final: {roc_auc:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    tee = Tee(OUTPUT_LOG)
    sys.stdout = tee
    try:
        main()
    finally:
        tee.close()
        print(f"\n✓ Output guardado en: {OUTPUT_LOG}")