import json, math
from functools import lru_cache
from pathlib import Path
CARPETA=Path(__file__).resolve().parent/'modelos'
@lru_cache(maxsize=1)
def cargar():
    import keras, joblib
    return keras.models.load_model(CARPETA/'modelo_tiempo.keras'),joblib.load(CARPETA/'preprocesador.joblib'),json.loads((CARPETA/'metadata.json').read_text(encoding='utf-8'))
def predecir(datos):
    import pandas as pd
    modelo,prep,meta=cargar()
    rutas={(o.strip().casefold(),d.strip().casefold()):(o,d) for o,d in meta['rutas']}
    clave=(datos['origen'].strip().casefold(),datos['destino'].strip().casefold())
    if clave not in rutas: raise ValueError('Ruta no observada durante el entrenamiento.')
    entrada={**datos,'origen':rutas[clave][0],'destino':rutas[clave][1]}
    h=float(modelo.predict(prep.transform(pd.DataFrame([entrada])),verbose=0)[0][0])
    if not math.isfinite(h) or h<=0: raise RuntimeError('Predicción inválida')
    return h
