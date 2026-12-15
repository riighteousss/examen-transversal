# EP2 — AVY1103 Deep Learning: Reconocimiento Facial (API + App Multiplataforma iOS / Android)

Aplicación de Visión Artificial que captura una fotografía (cámara o galería), la convierte a una matriz RGB 128×128×3 (49.152 bytes) y la envía a un backend FastAPI con una Red Neuronal Convolucional (CNN). La API clasifica el rostro y responde con el nombre de la persona o indicando que no está registrada en la base de datos.

---

## 📱 ¿Esta aplicación sirve para iPhone (iOS)?

**Sí, es 100% compatible tanto con iPhone (iOS) como con Android.**

Para que funcione en iPhone se implementaron los siguientes ajustes necesarios por las políticas de Apple:
1. **Permisos de Privacidad en iOS (`ios/Runner/Info.plist`)**:
   - `NSCameraUsageDescription`: Autorización para acceder a la cámara del iPhone.
   - `NSPhotoLibraryUsageDescription`: Autorización para seleccionar fotos desde la app Fotos/Galería.
   - `NSMicrophoneUsageDescription`: Autorización de audio requerida por la API de cámara.
2. **Seguridad de Red (App Transport Security - ATS)**:
   - Configurado en `Info.plist` para permitir conexiones HTTP de desarrollo a servidores en red local (ej. `http://192.168.x.x:8000`) o en la nube (`https://...`).
3. **Selector de Fuente de Imagen**:
   - Ahora incluye botón de **Cámara** y botón de **Galería** (esencial si pruebas en el Simulador de iPhone en Mac donde no hay cámara de hardware).
4. **Configurador de URL en Vivo**:
   - Toca el icono de configuración (o el chip de la URL en la barra superior) para escribir o cambiar la URL de la API sin tener que recompilar la aplicación.

> **Nota para compilar en iPhone**:
> Apple exige **macOS con Xcode** para generar el archivo instalable de iOS (`.ipa`) o para instalar la app vía cable USB.
> - Si tienes Mac: Ejecuta `flutter run -d ios` o conecta tu iPhone y ábrelo en Xcode.
> - Si estás en Windows: Puedes probar la app en **Android** (`flutter run` / `flutter build apk`) o ejecutar la app en **Flutter Web** (`flutter run -d chrome`), o usar servicios de compilación en la nube (como Codemagic o GitHub Actions).

---

## Dataset y configuración local

El dataset y sus credenciales se entregan por separado y no forman parte de este repositorio. Usa únicamente una copia cuya utilización esté autorizada. El cuaderno de Colab incluye una celda explícita para recuperar el repositorio de datos y ejecutar `dvc pull`; esa descarga solo ocurre cuando ejecutas la celda y requiere el acceso que proporcione el responsable del dataset. Las fotos y credenciales no se guardan en este repositorio.

El archivo local `dataset_aliases.local.json` debe tener esta estructura (completa los valores solo en tu copia local):

```json
{
  "folder_to_subject_id": {
    "<carpeta-alterna>": "<id canónico de sujetos.csv>"
  },
  "unknown_folders": ["<id-local-desconocido>"]
}
```

La aplicación de entrenamiento agrupa internamente por la etiqueta canónica indicada en `sujetos.csv`, pero presenta solo IDs anónimos en reportes y gráficas. El mapeo local no se sube a Git.

### ¿Cómo se conecta la app con el modelo?

Una aplicación móvil **no puede conectarse en vivo a un repositorio de Git/DVC para comparar fotos pixel por pixel** en tiempo real. La arquitectura de Deep Learning sigue estas etapas:

```
[1. Dataset autorizado (fuera de este repositorio)]
   - Imágenes y sujetos.csv permanecen privados
                   │
                   ▼
[2. Entrenamiento en Google Colab / Notebook]
   - Configura localmente imágenes, sujetos.csv y alias.
   - Entrena y evalúa 12 configuraciones de CNN.
   - Genera: 'modelo_cnn.keras' y 'clases.json'.
                   │
                   ▼
[3. API Backend (FastAPI / Render / Local)]
   - Carga artefactos generados localmente.
   - Expone endpoints: GET /health y POST /predict.
                   ▲
                   │ Envia matriz RGB 128x128x3
                   │ Recibe: { "reconocido": true, "nombre": "<etiqueta local>" }
                   │
[4. App Móvil Flutter (iPhone & Android)]
   - Toma foto -> resize 128x128 -> POST /predict -> muestra resultado en pantalla.
```

---

## 📂 Estructura del Proyecto

| Carpeta / Archivo | Descripción |
|---|---|
| `notebook/Examen_Transversal_Transformers.ipynb` | Examen transversal: búsqueda de 12 variantes CNN EP2 y comparación con ViT |
| `notebook/entrenamiento_dataset_vision.py` | Script para configurar localmente el dataset autorizado, unificar etiquetas y entrenar las 12 CNN |
| `notebook/EP2_Entrenamiento_CNN.ipynb` | Cuaderno de Evaluación 2; requiere rutas y configuración local del dataset |
| `api/main.py` | Backend FastAPI con CORS, carga de modelo y mapeo de `sujetos.csv` |
| `api/requirements.txt` | Dependencias del backend (`fastapi`, `uvicorn`, `tensorflow-cpu`, `numpy`) |
| `api/Dockerfile` | Contenedor Docker para despliegue en la nube (Render, Railway, etc.) |
| `app/lib/main.dart` | App Flutter con soporte para Cámara + Galería, selector de URL y estado de API |
| `app/pubspec.yaml` | Dependencias Flutter (`http`, `image_picker`, `image`, `cupertino_icons`) |
| `app/ios/Runner/Info.plist` | Configuración y permisos para iPhone (cámara, galería, ATS) |
| `app/android/app/src/main/AndroidManifest.xml` | Permisos de Android (cámara, almacenamiento, internet) |

---

## 🚀 Guía Paso a Paso

### Paso 1: Entrenar el modelo con datos autorizados

1. Obtén del responsable el acceso autorizado al remoto DVC; los datos no están incluidos en este repositorio.
2. En **Google Colab**, ejecuta las celdas de configuración y recuperación DVC del cuaderno. Se clona el repositorio de datos en el entorno temporal y se recuperan las imágenes autorizadas. En local, apunta `DATASET_DIR` y `SUBJECTS_CSV` a tus archivos autorizados.
3. Configura el archivo local `dataset_aliases.local.json` según el esquema anterior y ejecuta `notebook/entrenamiento_dataset_vision.py` o las celdas del notebook.
4. Al finalizar se generarán:
   - `modelo_cnn.keras`: Pesos de la mejor red neuronal.
   - `clases.json`: Etiquetas locales de clases y umbral de confianza calibrado.
5. Para ejecutar la API localmente, coloca los artefactos generados dentro de `api/`. Se excluyen intencionalmente de Git: los pesos y las etiquetas pueden revelar información biométrica o identidades.

> **Protección de datos:** `sujetos.csv`, `dataset_aliases.local.json`, fotos, resultados, `clases.json` y pesos son locales y están excluidos de Git. El archivo local permite unificar carpetas de alias y señalar carpetas desconocidas sin publicar la asociación entre identidades y datos. No publiques ese archivo ni resultados que muestren nombres o imágenes.

---

### Paso 2: Ejecutar la API (FastAPI)

1. Abre tu terminal en la carpeta `api/`:
   ```bash
   cd api
   pip install -r requirements.txt
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```
2. Abre tu navegador en `http://localhost:8000/docs` para ver y probar la documentación Swagger interactiva.
3. Para desplegar en la nube gratis:
   - Construye la imagen desde un entorno privado y autorizado, proporcionando localmente `modelo_cnn.keras` y `clases.json`. No subas fotos, etiquetas de personas ni pesos entrenados al repositorio.
   - Crea un **Web Service** en [Render.com](https://render.com) seleccionando el entorno **Docker**.
   - Obtendrás una URL pública segura (ej: `https://mi-reconocimiento.onrender.com`).

---

### Paso 3: Ejecutar la App Móvil

Dentro de la carpeta `app/`:

#### En Android:
```bash
cd app
flutter run
```
Para generar el instalador APK:
```bash
flutter build apk --release
```
El archivo queda en: `build/app/outputs/flutter-apk/app-release.apk`.

#### En iPhone (iOS):
1. Asegúrate de tener los pods instalados:
   ```bash
   cd app/ios
   pod install
   cd ..
   ```
2. Ejecuta en el simulador o dispositivo físico conectado:
   ```bash
   flutter run -d ios
   ```

---

## 📡 Cómo conectar la App Móvil con la API según el entorno

| Entorno de la App | URL a ingresar en la app |
|---|---|
| **Simulador de iPhone (iOS Simulator)** | `http://127.0.0.1:8000` |
| **iPhone Físico (conectado al mismo Wi-Fi que tu PC)** | `http://192.168.X.X:8000` *(IP local de tu PC)* |
| **Emulador de Android** | `http://10.0.2.2:8000` |
| **Android Físico (conectado al mismo Wi-Fi)** | `http://192.168.X.X:8000` |
| **Cualquier teléfono fuera de casa / Nube** | `https://tu-api.onrender.com` *(o túnel ngrok)* |

> Puedes cambiar la URL directamente desde el botón **Ajustes (⚙️)** de la app sin necesidad de recompilar el código.

---

## 🔬 Especificación Técnica del Modelo
- **Entrada:** Matriz `128×128×3` (RGB uint8, valores entre 0 y 255).
- **Preprocesamiento interno:** Capa `Rescaling(1./255)` integrada en la CNN (evita discrepancias de normalización).
- **Data Augmentation integrado:** Volteo horizontal, rotación aleatoria de ±15°, zoom de 10% y variación de brillo (solo activo en entrenamiento).
- **Métrica de selección:** F1-Score Macro en el conjunto de validación.
- **Detección de desconocidos:** Si la probabilidad máxima predicha es menor que el `umbral` (por defecto `0.60`), la API responde `"reconocido": false`.

## Examen transversal — Vision Transformer

Para el examen final en Google Colab, abre y ejecuta `notebook/Examen_Transversal_Transformers.ipynb`. `notebook/EP2_Entrenamiento_CNN.ipynb` es la referencia de la evaluación anterior; ambos requieren el mismo dataset autorizado configurado localmente.

El cuaderno [`notebook/Examen_Transversal_Transformers.ipynb`](notebook/Examen_Transversal_Transformers.ipynb) extiende la Evaluación 2 y compara ViT-B/16 preentrenado en ImageNet con una búsqueda reproducible de las 12 CNN originales (1/2/3 bloques × 4 regularizaciones), seleccionada por F1 macro de validación y luego menor `val_loss`. Los pesos históricos seleccionados no están disponibles; la CNN reentrenada reproduce el procedimiento y no se presenta como el mismo artefacto. El loader aplica `sujetos.csv` y `dataset_aliases.local.json` para unificar las etiquetas, conserva desconocidos separados y muestra solo IDs anónimos. Incluye métricas macro, matrices de confusión, latencia/tamaño, contexto de negocio, privacidad y referencias APA.

El dataset y los resultados no están incluidos: recupera las imágenes autorizadas con DVC y configura `DATASET_DIR`/`SUBJECTS_CSV` antes de ejecutar el cuaderno. No se publican fotos, credenciales ni métricas no verificadas. Se recomienda Colab con GPU; las celdas detienen la ejecución con una indicación clara si faltan datos. La búsqueda CNN y ViT comparten las mismas particiones. Como no hay mediciones del dataset autorizado, la app/API permanecen intactas; cualquier migración requiere demostrar una mejora en el dispositivo objetivo. El ViT del cuaderno es PyTorch y no es compatible directamente con el endpoint TensorFlow existente.

> **Privacidad y seguridad:** el reconocimiento facial trata información biométrica. Usa únicamente datos con autorización y consentimiento informado; limita propósito, acceso y retención, y no despliegues el prototipo para vigilancia o decisiones de alto impacto. Mantén las fotos, credenciales DVC, pesos y archivos de clases fuera de este repositorio.
