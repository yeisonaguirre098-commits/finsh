# Taller Resuelto — DeepFace

Respuestas basadas en el código real del proyecto (`main.py`, `modules/`), en el código y documentación oficial de la librería instalada (`deepface 0.0.105`), en la bibliografía original de DeepFace y en lo observado al ejecutar el proyecto en este equipo.

---

## 1. ¿Qué es DeepFace y qué puede detectar o analizar?

En visión por computador el término **DeepFace** suele referirse a dos cosas estrechamente relacionadas (conviene mencionar ambas en una sustentación):

1. **La librería/framework Python `deepface`** (la que usa este proyecto en `main.py`, versión `0.0.105`): es un framework ligero e híbrido de **reconocimiento facial y análisis de atributos faciales** que integra varios modelos del estado del arte y ejecuta automáticamente el flujo completo: detectar rostro → alinear → normalizar → representar/analizar.
2. **El modelo original DeepFace (2014)**: una arquitectura pionera de aprendizaje profundo para verificación facial presentada por Facebook AI Research.

### ¿Qué puede detectar o analizar la librería `deepface`?

- **Análisis de atributos faciales** (`DeepFace.analyze`, que es exactamente lo que ejecuta `main.py`):
  - **Edad aparente (`age`)**: estima la edad en años (de 0 a 100 mediante suma ponderada de probabilidades).
  - **Género aparente (`gender` / `dominant_gender`)**: clasifica en dos categorías (`Woman` y `Man`) y entrega su porcentaje de confianza.
  - **Raza / fenotipo étnico (`race` / `dominant_race`)**: clasifica en 6 categorías (`asian`, `indian`, `black`, `white`, `middle eastern`, `latino hispanic`) con sus porcentajes.
  - **Emoción / expresión facial (`emotion` / `dominant_emotion`)**: clasifica en 7 expresiones (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`) con sus porcentajes.
  - **Región del rostro (`region`) y confianza de detección (`face_confidence`)**: coordenadas `(x, y, w, h)` usadas en `main.py` para dibujar el rectángulo verde.
- **Otras capacidades que incluye `deepface` (no usadas todavía en `main.py`):**
  - **Verificación facial 1:1** (`DeepFace.verify`): determina si dos imágenes corresponden a la misma persona.
  - **Reconocimiento / búsqueda 1:N** (`DeepFace.find`, `register`, `search`): busca una identidad dentro de una carpeta o base de datos.
  - **Extracción de embeddings** (`DeepFace.represent`): convierte un rostro en un vector numérico multidimensional.
  - **Anti-spoofing** (`anti_spoofing=True`): evalúa si el rostro es real o una suplantación (foto/pantalla).

---

## 2. ¿Quién desarrolló DeepFace y a qué empresa pertenece?

Aquí es muy importante hacer la distinción exacta entre el modelo original y la librería Python:

- **Modelo original DeepFace (2014):** fue desarrollado por investigadores de **Facebook AI Research (FAIR)** —actualmente **Meta**—: **Yaniv Taigman, Ming Yang, Marc'Aurelio Ranzato y Lior Wolf**, y publicado en la conferencia CVPR 2014 (*"DeepFace: Closing the Gap to Human-Level Performance in Face Verification"*).
- **Librería Python `deepface` (usada en este proyecto):** es un proyecto independiente de código abierto (licencia MIT) creado y mantenido por **Sefik Ilkin Serengil**. No pertenece a Meta; en realidad es un *framework* que envuelve tanto el modelo DeepFace de Facebook como otros modelos de distintas instituciones (VGG-Face de Oxford, FaceNet de Google, ArcFace, OpenFace, etc.).

---

## 3. ¿Con cuántas imágenes fue entrenado DeepFace?

Nuevamente depende de si hablamos del modelo original de Meta o de los submodelos que ejecuta este proyecto:

- **Modelo original DeepFace de Facebook (2014):** fue entrenado con el conjunto de datos privado **Social Face Classification (SFC)**, compuesto por **4.4 millones de imágenes faciales etiquetadas** correspondientes a **más de 4,030 personas (identidades)** recopiladas en Facebook.
- **Modelos demográficos que ejecuta `main.py` en la librería `deepface 0.0.105`:**
  - **Edad y género** (`age_model_weights.onnx` y `gender_model_weights.onnx`): parten de la arquitectura base **VGG-Face** (entrenada originalmente con ~2.6 millones de imágenes de 2,622 personas) y se ajustan mediante *transfer learning* sobre el conjunto **IMDB-WIKI** (más de **500,000 imágenes** de celebridades con etiquetas de edad y género).
  - **Emociones** (`facial_expression_model_weights.onnx`): red neuronal convolucional entrenada sobre **FER2013** (~**35,887 imágenes** faciales de 48×48 píxeles en escala de grises).
  - **Raza/etnia** (`race_model_single_batch.onnx`): modelo basado en la arquitectura VGG-Face entrenado/ajustado con conjuntos de datos faciales etiquetados por categoría étnica.

---

## 4. ¿Qué tecnologías y algoritmos utiliza DeepFace?

### En el proyecto real (`main.py` y `deepface 0.0.105`)

1. **Lenguaje y librerías principales instaladas en `DeepFace/venv`:**
   - **Python 3.11.9**
   - **OpenCV (`opencv-python 4.11.0.86`)**: captura el video de la cámara (`cv2.VideoCapture(0)`), dibuja rectángulos y textos (`cv2.rectangle`, `cv2.putText`), muestra la ventana (`cv2.imshow`) y aporta el detector facial seleccionado (`detector_backend="opencv"`).
   - **ONNX Runtime (`onnxruntime 1.32.0`)**: es el **motor de inferencia por defecto** de `deepface 0.0.105` (en lugar de requerir TensorFlow o PyTorch completos, aunque la librería también soporta ambos como opcionales).
   - **NumPy (`2.4.6`)** y **Pandas (`3.1.2`)**: manejo de matrices de imagen, tensores y tablas.
   - **gdown / requests / tqdm**: descarga automática de pesos preentrenados y barras de progreso en consola.
2. **Algoritmos usados paso a paso en `main.py`:**
   - **Detección facial (`detector_backend="opencv"`):** clasificadores en cascada **Haar Cascade** de OpenCV (algoritmo clásico rápido de Viola-Jones) + alineación facial basada en la posición de los ojos (`align=True` por defecto en `DeepFace.analyze`).
   - **Análisis de edad, género y raza:** **Redes Neuronales Convolucionales (CNN)** con arquitectura base **VGG-Face** (entradas RGB de `224×224` píxeles) exportadas a formato **ONNX**. Para edad usa cálculo de esperanza matemática (suma ponderada de probabilidades de 0 a 100, similar a DEX).
   - **Análisis de emociones:** una **CNN ligera** que convierte el rostro a **escala de grises de `48×48` píxeles** antes de inferir las 7 emociones.
3. **En el modelo original DeepFace (2014) y en el resto de la librería:**
   - El paper original combinaba **alineación 3D explícita** (transformación afín por partes sobre un modelo 3D) con una **CNN profunda de 9 capas** (~120 millones de parámetros, con capas localmente conectadas sin compartición de pesos).
   - Para reconocimiento facial (`verify`/`find`), la librería `deepface` además ofrece detectores modernos (`RetinaFace`, `MTCNN`, `SSD`, `YOLO`, `MediaPipe`, `YuNet`, `CenterFace`), modelos de embeddings (`VGG-Face`, `Facenet`, `Facenet512`, `ArcFace`, `Dlib`, `SFace`, `GhostFaceNet`, `Buffalo_L`, `FbDeepFace`) y métricas de distancia (**similitud coseno**, euclidiana, euclidiana L2 y angular).

---

## 5. ¿Qué tan precisos son los resultados de DeepFace y cuáles son sus limitaciones?

### Precisión reportada (documentación oficial y benchmarks)

- **Modelo original DeepFace de Facebook (2014):** alcanzó **97.35% ($\pm$ 0.25%)** de precisión en verificación facial sobre el benchmark *Labeled Faces in the Wild* (LFW), muy cerca del desempeño humano (**97.53%**).
  - *Dato curioso verificado en el código fuente de `deepface 0.0.105` (`FbDeepFace.py`):* la reimplementación abierta del modelo `DeepFace` incluida en la librería alcanza solo ~69.0% en LFW y la propia librería advierte usar modelos más modernos como `ArcFace` o `Facenet512` para reconocimiento en producción.
- **Modelos de atributos faciales usados en `main.py` (documentación de `deepface 0.0.105`):**
  - **Edad aparente:** error absoluto medio (**MAE**) de **$\pm$ 4.65 años**.
  - **Género aparente:** **97.44% de exactitud (*accuracy*)**, 96.29% de precisión y 95.05% de sensibilidad (*recall*).
  - **Emoción y raza:** son más sensibles al contexto, iluminación, ángulo y sesgos de los datasets de entrenamiento.

### Limitaciones técnicas y lo observado al ejecutar `main.py`

1. **Rendimiento en CPU (observado en este equipo):**
   - La **primera inferencia** tardó **~12 segundos** al cargar los 4 modelos ONNX en memoria.
   - Cada ciclo posterior de análisis (cada 20 fotogramas) tardó entre **2 y 3 segundos** para los 4 atributos. Esto provoca breves pausas en la fluidez del video cada 20 fotogramas.
2. **Limitaciones del detector `opencv` (Haar Cascade):**
   - Es rápido, pero falla con facilidad ante **rostros de perfil, inclinados, con gafas/tapabocas o poca iluminación**.
3. **Efecto de `enforce_detection=False` en `main.py`:**
   - Cuando no hay ningún rostro frente a la cámara, `DeepFace.analyze` no lanza error; en su lugar puede analizar el fotograma completo devolviendo una detección con `face_confidence = 0` y valores poco fiables.
4. **Sesgos y carácter probabilístico:**
   - Las estimaciones de **edad, género, raza y emoción** son aproximaciones estadísticas basadas en rasgos visuales y en los datasets con los que fueron entrenados (por ejemplo, IMDB-WIKI tiene fuerte sesgo hacia celebridades); nunca representan la identidad real ni el estado emocional verdadero de una persona.
   - El modelo de género es estrictamente binario (`Woman` / `Man`).
5. **Privacidad:**
   - El procesamiento biométrico requiere cuidados éticos y legales (no almacenar imágenes faciales ni datos personales sin consentimiento).

> **Para validar frente a tu cámara (sin inventar resultados):**
> Al ejecutar `python main.py`, puedes anotar tus observaciones reales en estas 4 pruebas rápidas:
> - **Luz frontal normal:** si la edad estimada está dentro de $\pm$ 5–8 años y si género/emoción se mantienen estables.
> - **Cambio de expresión:** sonreír (`happy`), gesto neutro (`neutral`) y sorpresa (`surprise`) para ver cuánto tarda en actualizarse (recuerda que analiza cada 20 fotogramas).
> - **Giro de cabeza o poca luz:** comprobar si el rectángulo verde se pierde o si cambian bruscamente las etiquetas.
> - **Sin nadie frente a la cámara:** observar si sigue mostrando resultados falsos debido a `enforce_detection=False`.

---

## 6. ¿Cuánto pesa el modelo completo de DeepFace?

Medición **exacta en disco** de los pesos descargados en este equipo (`C:\Users\Yeison Aguirre\.deepface\weights\`) tras ejecutar `main.py` con `deepface 0.0.105` (backend ONNX):

| Archivo de modelo | Atributo que analiza | Tamaño en bytes | Tamaño en MiB |
| --- | --- | ---: | ---: |
| `age_model_weights.onnx` | Edad aparente | 538,693,014 | 513.74 MiB |
| `gender_model_weights.onnx` | Género aparente | 537,070,600 | 512.19 MiB |
| `race_model_single_batch.onnx` | Raza / etnia | 537,136,152 | 512.25 MiB |
| `facial_expression_model_weights.onnx` | Emoción / expresión | 5,947,004 | 5.67 MiB |
| **Total (4 modelos usados en `main.py`)** | **Análisis facial completo** | **1,618,846,770** | **1,543.85 MiB (~1.51 GiB / ~1.62 GB)** |

### ¿Por qué pesan tanto edad, género y raza, y tan poco emoción?
- **Edad, género y raza** reutilizan la arquitectura profunda **VGG-Face** (decenas de millones de parámetros), por lo que cada archivo `.onnx` pesa alrededor de **512–514 MiB**.
- **Emoción** utiliza una CNN mucho más pequeña de entrada `48×48` en escala de grises, por eso pesa solo **5.67 MiB**.
- **Nota adicional:** si además del análisis de atributos (`analyze`) se usara reconocimiento facial (`verify`/`find`), cada modelo de reconocimiento descargaría un archivo adicional (por ejemplo, `VGG-Face` pesa ~550 MB, mientras que modelos más compactos como `Facenet` o `SFace` pesan entre ~37 MB y ~100 MB). El peso total real depende de los modelos que tu aplicación invoque, porque DeepFace los descarga bajo demanda.
