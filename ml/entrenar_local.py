"""Script local para generar datos de prueba (si no existe viajes.csv) y entrenar el modelo de RíoRutas."""

from importlib.metadata import version
from pathlib import Path
import json
import random

RAIZ_ML = Path(__file__).resolve().parent
CSV_PATH = RAIZ_ML / "viajes.csv"
OUT_ARTEFACTOS = RAIZ_ML / "artefactos"
OUT_MODELOS = RAIZ_ML.parent / "riorutas-ml" / "prediccion" / "modelos"

# Coordenadas fluviales aproximadas (km acumulados de referencia sobre ejes amazónicos)
PUERTOS_KM = {
    "Iquitos": 0,
    "Indiana": 42,
    "Mazan": 55,
    "Tamshiyacu": 48,
    "Nauta": 100,
    "Requena": 160,
    "Pevas": 195,
    "Caballococha": 320,
    "Lagunas": 410,
    "Yurimaguas": 540,
    "Contamana": 690,
    "Pucallpa": 980,
}

VELOCIDAD_KMH = {
    "lancha": 13.5,
    "ferry": 26.0,
    "rapido": 36.0,
}

FACTOR_SENTIDO = {
    "bajada": 0.85,
    "surcada": 1.25,
}

FACTOR_TEMPORADA = {
    "creciente": 0.94,
    "vaciante": 1.08,
}


def generar_csv_demo(destino: Path) -> None:
    """Genera un dataset de desarrollo con todas las combinaciones de puertos y distancias variadas."""
    import csv

    rng = random.Random(42)
    puertos = list(PUERTOS_KM.keys())
    filas = []

    for origen in puertos:
        for dest in puertos:
            if origen == dest:
                continue
            dist_ref = max(25, abs(PUERTOS_KM[dest] - PUERTOS_KM[origen]))
            for tipo, vel in VELOCIDAD_KMH.items():
                for sentido, f_sent in FACTOR_SENTIDO.items():
                    for temporada, f_temp in FACTOR_TEMPORADA.items():
                        # Variamos la distancia por tramo para que el modelo aprenda la relación km -> horas
                        escala = rng.choice([0.35, 0.7, 1.0, 1.35])
                        dist = round(max(10.0, min(2500.0, dist_ref * escala * rng.uniform(0.95, 1.05))), 1)
                        dur = (dist / vel) * f_sent * f_temp * rng.uniform(0.95, 1.05)
                        filas.append([
                            origen,
                            dest,
                            tipo,
                            sentido,
                            temporada,
                            dist,
                            round(dur, 2),
                        ])

    with destino.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "origen",
            "destino",
            "tipo_embarcacion",
            "sentido",
            "temporada",
            "distancia_km",
            "duracion_horas",
        ])
        writer.writerows(filas)


def entrenar(regenerar_demo: bool = False) -> None:
    """Ejecuta limpieza, entrenamiento, validación y exportación de artefactos."""
    import joblib
    import keras
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if regenerar_demo or not CSV_PATH.exists():
        generar_csv_demo(CSV_PATH)
        print(f"Generado dataset de prueba en {CSV_PATH}")

    keras.utils.set_random_seed(42)
    cat = ["origen", "destino", "tipo_embarcacion", "sentido", "temporada"]
    num = ["distancia_km"]

    df = pd.read_csv(CSV_PATH)[cat + num + ["duracion_horas"]].copy()
    for c in cat:
        df[c] = df[c].astype("string").str.strip()
    for c in num + ["duracion_horas"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna()
    df = df[np.isfinite(df[num + ["duracion_horas"]]).all(axis=1)]
    df = df[df.distancia_km.between(1, 3000) & (df.duracion_horas > 0) & (df.origen != df.destino)]
    df = df[
        df.tipo_embarcacion.isin(["lancha", "rapido", "ferry"])
        & df.sentido.isin(["surcada", "bajada"])
        & df.temporada.isin(["creciente", "vaciante"])
    ]
    df = df[(df[cat] != "").all(axis=1)]
    assert len(df) >= 300, f"Se requieren al menos 300 viajes limpios, hay {len(df)}"

    x_tr, x_te, y_tr, y_te = train_test_split(
        df[cat + num], df.duracion_horas.to_numpy(), test_size=0.2, random_state=42
    )
    x_a, x_v, y_a, y_v = train_test_split(x_tr, y_tr, test_size=0.2, random_state=42)

    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("num", StandardScaler(), num),
    ])
    a = prep.fit_transform(x_a)
    v = prep.transform(x_v)
    t = prep.transform(x_te)

    modelo = keras.Sequential([
        keras.layers.Input(shape=(a.shape[1],)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, activation="softplus"),
    ])
    modelo.compile(optimizer="adam", loss="mse", metrics=["mae"])
    modelo.fit(
        a,
        y_a,
        validation_data=(v, y_v),
        epochs=200,
        batch_size=32,
        verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)],
    )

    pred = modelo.predict(t, verbose=0).ravel()
    mae = float(np.mean(abs(y_te - pred)))
    base = float(np.mean(abs(y_te - y_a.mean())))
    print(f"Filas limpias: {len(df)} | MAE modelo: {mae:.2f} h | MAE base: {base:.2f} h")
    assert mae < base, "El modelo no supera la base: revisar datos"

    OUT_ARTEFACTOS.mkdir(exist_ok=True)
    OUT_MODELOS.mkdir(parents=True, exist_ok=True)

    metadata = {
        "version": "1.0",
        "mae_test": round(mae, 2),
        "mae_base": round(base, 2),
        "filas": len(df),
        "rutas": x_a[["origen", "destino"]].drop_duplicates().values.tolist(),
    }
    req_text = "\n".join(
        f"{n}=={version(n)}"
        for n in ["tensorflow", "keras", "scikit-learn", "numpy", "pandas", "joblib"]
    )

    for carpeta in (OUT_ARTEFACTOS, OUT_MODELOS):
        modelo.save(carpeta / "modelo_tiempo.keras")
        joblib.dump(prep, carpeta / "preprocesador.joblib")
        (carpeta / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
        )

    (OUT_ARTEFACTOS / "requirements-ml.txt").write_text(req_text + "\n", encoding="utf-8")
    print(f"Rutas registradas: {len(metadata['rutas'])} | Artefactos exportados en {OUT_MODELOS}")


if __name__ == "__main__":
    import sys

    entrenar(regenerar_demo="--regenerar-demo" in sys.argv)
