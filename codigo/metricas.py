"""
metricas.py — Métricas del Cuadro 3.x y comparación con la línea base (Sección 4.6.2).
"""

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_squared_error, r2_score)

CUADRANTES = ["Q1", "Q2", "Q3", "Q4"]


def metricas_regresion(v, a, v_pred, a_pred) -> dict:
    """MSE, Pearson y R^2 por dimensión, más el MSE promedio (criterio de selección)."""
    r = {}
    for nombre, y, yp in (("valencia", v, v_pred), ("activacion", a, a_pred)):
        y, yp = np.asarray(y, float), np.asarray(yp, float)
        r[f"mse_{nombre}"] = mean_squared_error(y, yp)
        r[f"pearson_{nombre}"] = pearsonr(y, yp)[0] if np.std(yp) > 0 else float("nan")
        r[f"r2_{nombre}"] = r2_score(y, yp)
    r["mse_promedio"] = (r["mse_valencia"] + r["mse_activacion"]) / 2
    return r


def cuadrante_desde_va(v, a) -> np.ndarray:
    """Q1: v>=0,a>=0 | Q2: v<0,a>=0 | Q3: v<0,a<0 | Q4: v>=0,a<0."""
    v, a = np.asarray(v), np.asarray(a)
    return np.where(a >= 0, np.where(v >= 0, "Q1", "Q2"),
                            np.where(v >= 0, "Q4", "Q3"))


def metricas_cuadrante(cuadrante_real, v_pred, a_pred) -> dict:
    q_pred = cuadrante_desde_va(v_pred, a_pred)
    return {"exactitud_cuadrante": accuracy_score(cuadrante_real, q_pred),
            "f1_macro_cuadrante": f1_score(cuadrante_real, q_pred, average="macro",
                                           labels=CUADRANTES, zero_division=0),
            "matriz_confusion": confusion_matrix(cuadrante_real, q_pred, labels=CUADRANTES)}


def metricas_clasificacion(y, probs, tau=0.5) -> dict:
    """Exactitud (coincidencia exacta del conjunto de etiquetas), F1 macro y micro."""
    y = np.asarray(y)
    pred = (np.asarray(probs) >= tau).astype(int)
    return {"exactitud": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "f1_micro": f1_score(y, pred, average="micro", zero_division=0)}


def ajustar_umbral(y_val, probs_val, candidatos=np.arange(0.1, 0.91, 0.05)) -> float:
    """Umbral tau que maximiza F1 macro en la validación de BRIGHTER."""
    mejores = [(metricas_clasificacion(y_val, probs_val, t)["f1_macro"], t) for t in candidatos]
    return float(max(mejores)[1])


# Línea base publicada (letras, MERGE) — Comparación 2
LINEA_BASE_MERGE = {"f1_cuadrante": 0.7140, "r2_activacion": 0.366, "r2_valencia": 0.569}



# Remuestreo pareado (paired bootstrap) — Sección 4.6.3
def _r2(y, yp):
    return 1 - ((y - yp) ** 2).sum() / ((y - y.mean()) ** 2).sum()


METRICAS_BOOTSTRAP = {
    "r2_valencia": lambda d: _r2(d["valencia"], d["valencia_pred"]),
    "r2_activacion": lambda d: _r2(d["activacion"], d["activacion_pred"]),
    "mse_promedio": lambda d: (((d["valencia"] - d["valencia_pred"]) ** 2).mean()
                               + ((d["activacion"] - d["activacion_pred"]) ** 2).mean()) / 2,
    "f1_macro_cuadrante": lambda d: f1_score(
        d["cuadrante"], cuadrante_desde_va(d["valencia_pred"], d["activacion_pred"]),
        average="macro", labels=CUADRANTES, zero_division=0),
}


def bootstrap_pareado(preds_base, preds_nueva, metrica, n=1000, semilla=0) -> dict:
    """Diferencia nueva - base con IC del 95 % (Berg-Kirkpatrick et al., 2012).

    preds_base, preds_nueva: listas de DataFrames de predicciones_test.csv, uno por
    semilla. En cada una de las n muestras se remuestrean las letras de test con
    reemplazo (las mismas para todas las corridas), la métrica se promedia sobre las
    semillas y se resta. Es significativa si el intervalo no contiene el 0.
    """
    f = METRICAS_BOOTSTRAP[metrica]
    columnas = ["id", "cuadrante", "valencia", "activacion", "valencia_pred", "activacion_pred"]
    base = [{c: df[c].values for c in columnas} for df in preds_base]
    nueva = [{c: df[c].values for c in columnas} for df in preds_nueva]
    for d in base + nueva:
        assert (d["id"] == base[0]["id"]).all(), "las predicciones no tienen las mismas letras en el mismo orden"

    def diferencia(idx):
        media = lambda corridas: np.mean([f({c: d[c][idx] for c in columnas}) for d in corridas])
        return media(nueva) - media(base)

    n_letras = len(base[0]["id"])
    rng = np.random.default_rng(semilla)
    difs = np.array([diferencia(rng.integers(0, n_letras, n_letras)) for _ in range(n)])
    inf, sup = np.percentile(difs, [2.5, 97.5])
    return {"metrica": metrica, "diferencia": float(diferencia(np.arange(n_letras))),
            "ic95_inf": float(inf), "ic95_sup": float(sup),
            "significativa": bool(inf > 0 or sup < 0)}