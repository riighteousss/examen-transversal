"""Entrenamiento de CNN con dataset y configuración de etiquetas locales.
Este script:
1. Lee un dataset autorizado indicado localmente, sin descargarlo.
2. Usa sujetos.csv y un mapeo local ignorado por Git para unificar carpetas alternas.
3. Mantiene separadas por carpeta las imágenes de identidades desconocidas.
4. Aplica una división estratificada segura para evitar errores con pocas fotos.
5. Entrena las 12 configuraciones de Redes Neuronales Convolucionales (CNN).
6. Selecciona el mejor modelo según F1-Score Macro en validación.
7. Exporta 'modelo_cnn.keras' y 'clases.json' listos para la API (api/main.py) y la app móvil (iOS / Android).
"""

import csv
import json
import os
import shutil
import time
import unicodedata
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import callbacks, layers, models

# -------------------------------------------------------------
# 1. Configuración de Rutas y Parámetros
# -------------------------------------------------------------
SEMILLA = 42
TAMANO_IMAGEN = 128
EPOCAS_MAXIMAS = 40
TAMANO_LOTE = 16

RUTA_IMAGENES = os.environ.get("DATASET_DIR", "/content/data/images")
RUTA_SUJETOS_CSV = os.environ.get("SUBJECTS_CSV", "/content/sujetos.csv")
RUTA_CONFIG_ETIQUETAS = os.environ.get("DATASET_LABEL_CONFIG", "dataset_aliases.local.json")
RUTA_SALIDA = "resultados"

os.makedirs(f"{RUTA_SALIDA}/curvas", exist_ok=True)
os.makedirs(f"{RUTA_SALIDA}/modelos", exist_ok=True)
np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)

print("Dispositivos GPU disponibles:", tf.config.list_physical_devices("GPU"))


# -------------------------------------------------------------
# 2. Funciones de Carga, Unificación de Alias y Normalización
# -------------------------------------------------------------
def normalizar_texto(texto):
    if not texto:
        return ""
    return unicodedata.normalize("NFC", str(texto)).strip()


def leer_imagen_rgb(ruta):
    img = cv2.imread(ruta)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (TAMANO_IMAGEN, TAMANO_IMAGEN))


def cargar_dataset(ruta_imagenes, ruta_csv, ruta_config):
    mapa_csv = {}
    if os.path.exists(ruta_csv):
        with open(ruta_csv, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for fila in reader:
                id_c = normalizar_texto(fila.get("id_carpeta", ""))
                nom = normalizar_texto(fila.get("nombre_original") or fila.get("nombre_normalizado", ""))
                if id_c and nom:
                    mapa_csv[id_c.lower()] = nom

    with open(ruta_config, encoding="utf-8") as archivo_config:
        config_etiquetas = json.load(archivo_config)
    alias_a_id = {
        normalizar_texto(carpeta).lower(): normalizar_texto(id_sujeto).lower()
        for carpeta, id_sujeto in config_etiquetas.get("folder_to_subject_id", {}).items()
    }
    desconocidos = {
        normalizar_texto(carpeta).lower()
        for carpeta in config_etiquetas.get("unknown_folders", [])
    }
    if not set(alias_a_id.values()).issubset(mapa_csv):
        raise ValueError("folder_to_subject_id debe referirse únicamente a IDs presentes en sujetos.csv.")
    id_por_etiqueta = {}
    for id_sujeto, etiqueta in sorted(mapa_csv.items()):
        id_por_etiqueta.setdefault(etiqueta, id_sujeto)

    imagenes_conocidos, etiquetas_conocidos = [], []
    fotos_desconocidas_por_carpeta = {}
    carpetas_sin_etiqueta = 0

    if not os.path.exists(ruta_imagenes):
        raise FileNotFoundError("Configura DATASET_DIR con la carpeta de imágenes autorizada.")

    for carpeta_id in sorted(os.listdir(ruta_imagenes)):
        ruta_carpeta = os.path.join(ruta_imagenes, carpeta_id)
        if not os.path.isdir(ruta_carpeta) or carpeta_id.startswith("."):
            continue

        c_norm = normalizar_texto(carpeta_id)
        c_lower = c_norm.lower()

        archivos = [os.path.join(ruta_carpeta, archivo) for archivo in os.listdir(ruta_carpeta)
                    if archivo.lower().endswith((".jpg", ".jpeg", ".png"))]
        if c_lower in desconocidos:
            imagenes = [img for ruta in archivos if (img := leer_imagen_rgb(ruta)) is not None]
            if imagenes:
                fotos_desconocidas_por_carpeta[carpeta_id] = imagenes
            continue
        if c_lower in mapa_csv:
            etiqueta = mapa_csv[c_lower]
        elif c_lower in alias_a_id:
            etiqueta = mapa_csv[alias_a_id[c_lower]]
        else:
            carpetas_sin_etiqueta += 1
            continue
        id_canonico = id_por_etiqueta[etiqueta]
        for ruta in archivos:
            img = leer_imagen_rgb(ruta)
            if img is not None:
                imagenes_conocidos.append(img)
                etiquetas_conocidos.append(id_canonico)

    if carpetas_sin_etiqueta:
        raise ValueError(
            f"Hay {carpetas_sin_etiqueta} carpetas sin ID canónico ni clasificación local; "
            "actualiza el archivo privado dataset_aliases.local.json."
        )

    return (np.array(imagenes_conocidos, dtype="uint8"),
            np.array(etiquetas_conocidos),
            fotos_desconocidas_por_carpeta)


def division_estratificada_segura(X_data, y_data, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """Garantiza que toda clase esté en train/val/test sin error de pocos miembros."""
    rng = np.random.RandomState(random_seed)
    idx_train, idx_val, idx_test = [], [], []

    for clase_id in np.unique(y_data):
        indices_clase = np.where(y_data == clase_id)[0]
        rng.shuffle(indices_clase)
        n = len(indices_clase)

        if n <= 2:
            idx_train.append(indices_clase[0])
            idx_val.append(indices_clase[-1])
            idx_test.append(indices_clase[-1])
        elif n == 3:
            idx_train.append(indices_clase[0])
            idx_val.append(indices_clase[1])
            idx_test.append(indices_clase[2])
        else:
            n_val = max(1, int(round(n * val_ratio)))
            n_test = max(1, int(round(n * test_ratio)))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            n_train = n - n_val - n_test
            idx_train.extend(indices_clase[:n_train])
            idx_val.extend(indices_clase[n_train:n_train + n_val])
            idx_test.extend(indices_clase[n_train + n_val:])

    idx_tr = np.array(idx_train)
    idx_v = np.array(idx_val)
    idx_te = np.array(idx_test)

    return X_data[idx_tr], X_data[idx_v], X_data[idx_te], y_data[idx_tr], y_data[idx_v], y_data[idx_te]


# -------------------------------------------------------------
# 3. Construcción de Modelos CNN
# -------------------------------------------------------------
def construir_cnn(numero_clases, numero_bloques, usar_dropout, usar_batchnorm, usar_aumento):
    entrada = layers.Input(shape=(TAMANO_IMAGEN, TAMANO_IMAGEN, 3))
    x = entrada
    if usar_aumento:
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomRotation(15 / 360)(x)
        x = layers.RandomZoom(0.1)(x)
        x = layers.RandomBrightness(0.2, value_range=(0, 255))(x)
    x = layers.Rescaling(1.0 / 255)(x)

    for filtros in [32, 64, 128][:numero_bloques]:
        x = layers.Conv2D(filtros, 3, padding="same")(x)
        if usar_batchnorm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    if usar_dropout:
        x = layers.Dropout(0.4)(x)
    salida = layers.Dense(numero_clases, activation="softmax")(x)
    return models.Model(entrada, salida)


# -------------------------------------------------------------
# 4. Flujo Principal de Ejecución
# -------------------------------------------------------------
def main():
    print("Cargando y unificando dataset...")
    if not os.path.isfile(RUTA_CONFIG_ETIQUETAS):
        raise FileNotFoundError("Crea dataset_aliases.local.json localmente; no lo subas al repositorio.")
    X, etiquetas_texto, fotos_desconocidas_por_carpeta = cargar_dataset(
        RUTA_IMAGENES, RUTA_SUJETOS_CSV, RUTA_CONFIG_ETIQUETAS
    )
    print(f"Total imágenes de alumnos conocidos: {len(X)}")
    print(f"Total fotos desconocidas separadas: {sum(map(len, fotos_desconocidas_por_carpeta.values()))}")

    codificador = LabelEncoder()
    y = codificador.fit_transform(etiquetas_texto)
    nombres_clases = list(codificador.classes_)
    numero_clases = len(nombres_clases)

    conteo = pd.Series(y).value_counts().reindex(range(numero_clases), fill_value=0)
    conteo.index = [f"clase_{i + 1:03d}" for i in range(numero_clases)]
    print("\nDistribución de fotos por clase anónima:")
    print(conteo)

    # División estratificada segura
    X_train, X_val, X_test, y_train, y_val, y_test = division_estratificada_segura(
        X, y, val_ratio=0.15, test_ratio=0.15, random_seed=SEMILLA
    )
    print(f"\nConjuntos: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    arquitecturas = {"CNN-A": 1, "CNN-B": 2, "CNN-C": 3}
    regularizaciones = {
        "Base": dict(usar_dropout=False, usar_batchnorm=False, usar_aumento=False),
        "+Dropout": dict(usar_dropout=True, usar_batchnorm=False, usar_aumento=False),
        "+BN+Dropout": dict(usar_dropout=True, usar_batchnorm=True, usar_aumento=False),
        "+Aug+BN+Dropout": dict(usar_dropout=True, usar_batchnorm=True, usar_aumento=True),
    }

    configuraciones = []
    for arch_nombre, bloques in arquitecturas.items():
        for reg_nombre, opciones in regularizaciones.items():
            configuraciones.append(dict(
                id=f"C{len(configuraciones)+1}",
                arquitectura=arch_nombre,
                regularizacion=reg_nombre,
                numero_bloques=bloques,
                **opciones
            ))

    print("\nEntrenando 12 configuraciones...")
    resultados, historiales = [], {}
    for cfg in configuraciones:
        tf.keras.backend.clear_session()
        modelo = construir_cnn(
            numero_clases,
            cfg["numero_bloques"],
            cfg["usar_dropout"],
            cfg["usar_batchnorm"],
            cfg["usar_aumento"]
        )
        modelo.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        control = [
            callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
        ]

        inicio = time.time()
        historia = modelo.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCAS_MAXIMAS,
            batch_size=TAMANO_LOTE,
            callbacks=control,
            verbose=0
        )
        h = historia.history
        mejor_epoca = int(np.argmin(h["val_loss"]))
        y_pred_val = np.argmax(modelo.predict(X_val, verbose=0), axis=1)

        val_acc = accuracy_score(y_val, y_pred_val)
        val_f1 = f1_score(y_val, y_pred_val, average="macro", zero_division=0)
        resultados.append({
            "id": cfg["id"],
            "arquitectura": cfg["arquitectura"],
            "regularizacion": cfg["regularizacion"],
            "val_accuracy": val_acc,
            "val_f1_macro": val_f1,
            "val_loss": h["val_loss"][mejor_epoca],
            "epocas": len(h["loss"]),
            "tiempo_seg": round(time.time() - inicio, 1),
            "parametros": modelo.count_params()
        })
        historiales[cfg["id"]] = h
        modelo.save(f"{RUTA_SALIDA}/modelos/{cfg['id']}.keras")
        print(f"[{cfg['id']}] {cfg['arquitectura']} {cfg['regularizacion']} -> Val Acc: {val_acc:.3f} | Val F1: {val_f1:.3f}")

    tabla = pd.DataFrame(resultados)
    tabla.to_csv(f"{RUTA_SALIDA}/resultados_12_configuraciones.csv", index=False)

    mejor = tabla.sort_values(["val_f1_macro", "val_loss"], ascending=[False, True]).iloc[0]
    print(f"\nMejor modelo seleccionado: {mejor['id']} ({mejor['arquitectura']} {mejor['regularizacion']})")

    modelo_final = tf.keras.models.load_model(f"{RUTA_SALIDA}/modelos/{mejor['id']}.keras")

    y_pred_test = np.argmax(modelo_final.predict(X_test, verbose=0), axis=1)
    acc_test = accuracy_score(y_test, y_pred_test)
    print(f"Accuracy en Test: {acc_test:.3f}")

    # Calibración del umbral
    confianza_validacion = modelo_final.predict(X_val, verbose=0)
    pred_val = confianza_validacion.argmax(axis=1)
    confianza_aciertos_val = confianza_validacion.max(axis=1)[pred_val == y_val]

    fotos_desconocidas = [img for grupo in fotos_desconocidas_por_carpeta.values() for img in grupo]
    if len(fotos_desconocidas) > 0:
        confianza_desc = modelo_final.predict(np.array(fotos_desconocidas), verbose=0).max(axis=1)
        umbrales = np.arange(0.30, 1.00, 0.01)
        puntajes = [((confianza_aciertos_val >= u).mean() + (confianza_desc < u).mean()) / 2 for u in umbrales]
        umbral_confianza = float(umbrales[int(np.argmax(puntajes))])
        print(f"Umbral calibrado con fotos desconocidas: {round(umbral_confianza, 2)}")
    else:
        umbral_confianza = float(max(0.5, np.percentile(confianza_aciertos_val, 10)))
        print(f"Umbral por percentil 10: {round(umbral_confianza, 2)}")

    # Exportar modelo y metadatos
    modelo_final.save(f"{RUTA_SALIDA}/modelo_cnn.keras")
    with open(f"{RUTA_SALIDA}/clases.json", "w", encoding="utf-8") as f:
        json.dump({
            "clases": nombres_clases,
            "umbral": umbral_confianza,
            "tamano_imagen": TAMANO_IMAGEN,
            "configuracion": f"{mejor['id']} {mejor['arquitectura']} {mejor['regularizacion']}"
        }, f, ensure_ascii=False, indent=2)

    # Copiar a carpeta api/ si existe
    if os.path.exists("../api"):
        shutil.copy(f"{RUTA_SALIDA}/modelo_cnn.keras", "../api/modelo_cnn.keras")
        shutil.copy(f"{RUTA_SALIDA}/clases.json", "../api/clases.json")
        print("Archivos copiados automáticamente a api/")

    print("\nEntrenamiento finalizado con éxito.")


if __name__ == "__main__":
    main()
