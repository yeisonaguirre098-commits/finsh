# Mejora Implementada: Registro Inteligente de Visitantes

## 1. ¿Qué problema resuelve?

En la versión original del proyecto (`main.py`), el sistema únicamente analizaba cada 20 fotogramas y dibujaba en pantalla la edad, género, raza y emoción de los rostros detectados. Eso presentaba varias limitaciones prácticas:

- **Sin memoria ni conteo real:** no sabía cuántos rostros había en pantalla ni cuántos visitantes habían pasado durante la sesión; si se intentaba contar por fotograma, se contaría repetidamente a la misma persona decenas de veces.
- **Falsos positivos sin rostro:** al usar `enforce_detection=False`, cuando no había nadie frente a la cámara DeepFace devolvía un resultado sobre todo el fotograma (`face_confidence = 0`), mostrando etiquetas erróneas en una escena vacía.
- **Sin control de confianza:** no distinguía entre una estimación confiable y una ambigua (por ejemplo, con poca luz o rostro de perfil).
- **Sin acciones automáticas ni registro auditable:** no disparaba alertas diferenciadas ni exportaba un resumen estructurado al finalizar la sesión.

La mejora **Registro Inteligente de Visitantes** resuelve estos puntos manteniendo intacto el análisis original de DeepFace y protegiendo la privacidad (no guarda imágenes ni rasgos biométricos).

---

## 2. ¿Cómo funciona?

Toda la lógica nueva se encapsuló en el módulo `modules/visitor_registry.py` con dos clases principales: `VisitorRecord` (datos de cada visitante) y `VisitorRegistry` (gestor de la sesión).

### Flujo paso a paso

1. **Filtrado de falsos positivos (`_es_rostro_valido`):**
   - Cada vez que `DeepFace.analyze(...)` devuelve resultados, se descartan las detecciones con `face_confidence <= 0` o cuya región abarque todo el fotograma desde `(0, 0)` (comportamiento típico de `enforce_detection=False` cuando no hay rostros).
2. **Seguimiento por proximidad espacial (`actualizar_detecciones`):**
   - Para evitar contar el mismo rostro en cada fotograma, cada detección válida se compara con los visitantes activos mediante dos métricas geométricas:
     - **IoU (*Intersection over Union*):** porcentaje de solapamiento entre el rectángulo previo y el nuevo.
     - **Distancia euclidiana entre centros:** cuántos píxeles se desplazó el centro del rostro.
   - Se realiza un emparejamiento 1 a 1 priorizando las coincidencias más cercanas. Si coincide, mantiene el mismo `ID`, actualiza su posición y suma tiempo en cámara.
   - Si un visitante activo deja de detectarse, el sistema tolera breves pérdidas (`max_analisis_perdidos = 2` ciclos o `max_segundos_sin_ver = 6.0` segundos) antes de marcarlo como salido (`activo = False`). Si la persona sale por más tiempo y vuelve a entrar, se registra como una nueva visita con un nuevo `ID`.
3. **Evaluación de confianza y estado "Indeterminado" (`_actualizar_clasificacion_y_accion`):**
   - Se lee el diccionario `gender` que devuelve DeepFace (`Woman` / `Man`, porcentajes de 0 a 100).
   - Si la confianza es menor al umbral configurado (**75.0%**), el visitante queda marcado como **`Indeterminado`** y **no ejecuta ninguna acción A ni B** ni suma a esas estadísticas.
4. **Acciones diferenciadas ejecutadas una sola vez (`_disparar_accion`):**
   - La bandera booleana `accion_ejecutada` garantiza que cada visitante dispare su acción **como máximo una vez** durante toda su permanencia:
     - **Estimación Femenina (Acción A):** reproduce un sonido agudo doble (`880 Hz` → `1100 Hz` con `winsound.Beep` en un hilo secundario para no congelar el video), muestra el banner magenta **`AVISO A`** en el panel por 3.5 segundos y suma `+1` a la estadística `Femenina`.
     - **Estimación Masculina (Acción B):** reproduce un sonido grave doble (`440 Hz` → `330 Hz`), muestra el banner cyan **`AVISO B`** por 3.5 segundos y suma `+1` a la estadística `Masculina`.
5. **Panel visual en tiempo real (`dibujar_interfaz`):**
   - Dibuja una etiqueta compacta debajo de cada rostro activo (`ID #X | Estimación (Confianza%)`) sin interferir con el rectángulo verde y textos originales de `main.py`.
   - Adjunta un panel lateral oscuro a la derecha (`np.hstack`) con:
     - Contador **En pantalla** y **Acumulado sesión**.
     - Estadísticas: **Femenina (Aviso A)**, **Masculina (Aviso B)** e **Indeterminado**.
     - Banner temporal del último aviso disparado.
     - Lista en vivo de cada rostro activo con **ID, presentación de género estimada, confianza (%) y tiempo en cámara (s)**.
6. **Exportación a CSV al cerrar (`exportar_csv`):**
   - Dentro del bloque `finally` de `main.py`, al cerrar con `ESC` o con el botón `X` de la ventana, congela la duración de los visitantes activos y crea un archivo en `registros/visitantes_YYYYMMDD_HHMMSS.csv` (codificación `utf-8-sig` para abrir correctamente en Excel) con las columnas:
     `fecha, hora, id, estimacion, confianza, duracion_seg`.
   - **Privacidad:** en ningún momento se guardan fotografías, fotogramas ni vectores biométricos.

---

## 3. Archivos creados y modificados

| Archivo | Estado | Descripción del cambio |
| --- | --- | --- |
| `modules/visitor_registry.py` | **Nuevo** | Implementa `VisitorRecord`, `VisitorRegistry`, filtro anti-falsos positivos, seguimiento IoU/distancia, acciones A/B con `winsound`, panel lateral OpenCV y exportación CSV. |
| `main.py` | **Modificado (mínimo)** | Importa `VisitorRegistry`, lo actualiza tras `DeepFace.analyze`, muestra el frame con `dibujar_interfaz(frame)`, soporta cierre con `ESC` o `X` y exporta el CSV en un bloque `try ... finally`. Se conservó intacto el análisis de edad, género, raza y emoción y el dibujo original. |
| `TALLER_RESUELTO.md` | **Nuevo** | Respuestas documentadas a las 6 preguntas de `Taller.md`. |
| `MEJORA.md` | **Nuevo** | Documentación técnica y guía de pruebas de la mejora. |

**Dependencias utilizadas:** únicamente las que ya tenía el proyecto (`opencv-python`, `numpy`, `deepface`) más la librería estándar de Python (`csv`, `datetime`, `time`, `math`, `os`, `threading`, `dataclasses`, `winsound`). No se instaló ninguna librería adicional.

---

## 4. Cómo probar la mejora

### Ejecución
En PowerShell, dentro de la carpeta `DeepFace`:

```powershell
.\venv\Scripts\python.exe main.py
```

*(O activando primero el entorno: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; .\venv\Scripts\Activate.ps1; python main.py`).*

### Casos de prueba recomendados

1. **Sin rostros:**
   - Retirarse de la cámara o tapar el lente.
   - **Resultado esperado:** `En pantalla: 0`, `Acumulado sesion: 0`, sin rectángulos falsos, sin sonidos ni avisos.
2. **Un rostro continuo:**
   - Ubicarse frente a la cámara durante 10–15 segundos moviendo levemente la cabeza.
   - **Resultado esperado:** aparece el rectángulo original (edad, género, raza, emoción) y la etiqueta `ID #1`; en el panel `En pantalla: 1`, `Acumulado sesion: 1`, el tiempo en cámara sube de forma continua y el sonido/aviso A o B suena **una sola vez**.
3. **Varios rostros simultáneos:**
   - Colocar dos o más personas frente a la cámara al mismo tiempo.
   - **Resultado esperado:** cada rostro recibe un ID distinto (`ID #1`, `ID #2`, ...), `En pantalla` refleja el total visible y cada rostro dispara su propia acción una sola vez según su estimación.
4. **Rostro que sale y vuelve a entrar:**
   - Salir completamente del encuadre por más de 6–7 segundos (hasta que `En pantalla` baje a `0`) y luego regresar.
   - **Resultado esperado:** la primera visita se cierra con su duración congelada y al regresar se registra como una nueva visita (`ID #2`), incrementando `Acumulado sesion`.
5. **Poca luz / baja confianza:**
   - Reducir la iluminación o girar parcialmente el rostro.
   - **Resultado esperado:** si el detector no encuentra rostro, no genera falsos positivos; si lo detecta con confianza `< 75%`, lo marca como **`Indeterminado`** en el panel y **no ejecuta** sonido ni suma a A/B.
6. **Cierre y verificación del CSV:**
   - Presionar **`ESC`** (o cerrar la ventana con **`X`**).
   - **Resultado esperado:** la consola imprime la ruta `registros\visitantes_YYYYMMDD_HHMMSS.csv`, el archivo contiene las columnas `fecha,hora,id,estimacion,confianza,duracion_seg` y la carpeta `registros/` no contiene ninguna imagen.

---

## 5. Limitaciones conocidas

- **Seguimiento espacial sin re-identificación biométrica:** por privacidad no se almacenan embeddings ni fotos del visitante. Por eso, si una persona sale de cámara varios segundos y vuelve a entrar (o se mueve muy rápido entre dos ciclos de análisis), se contará como una nueva visita.
- **Latencia en CPU por análisis completo:** `main.py` sigue ejecutando los 4 modelos (`age`, `gender`, `race`, `emotion`) cada 20 fotogramas (~2–3 segundos por análisis en CPU), por lo que la actualización del seguimiento ocurre al ritmo de esos ciclos.
- **Sensibilidad del detector `opencv` (Haar Cascade):** en poca luz, contraluces fuertes o ángulos de perfil muy marcados, Haar Cascade puede dejar de detectar el rostro (si se quisiera mayor robustez en luz baja, habría que cambiar el `detector_backend` a `retinaface` o `yunet`, a costa de más consumo de CPU).
- **Naturaleza probabilística y binaria del modelo de género:** DeepFace estima apariencia visual en solo dos clases (`Woman` / `Man`) y puede presentar sesgos o errores; el umbral de `75%` y el estado `Indeterminado` mitigan falsas activaciones, pero no eliminan el sesgo del modelo subyacente.
- **Cierre forzado del proceso:** si se mata el proceso abruptamente desde el administrador de tareas o terminando la tarea a la fuerza, no se ejecuta el bloque `finally` y no se exporta el CSV; siempre se debe cerrar con **`ESC`**, con la **`X`** de la ventana o con `Ctrl+C`.
- **Audio en Windows:** los sonidos diferenciados usan `winsound.Beep` (nativo de Windows). En otros sistemas operativos o equipos con audio deshabilitado, el aviso visual en pantalla y el registro en consola siguen funcionando sin generar error.
