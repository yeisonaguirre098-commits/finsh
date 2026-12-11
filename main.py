
import cv2
from deepface import DeepFace
from modules.visitor_registry import VisitorRegistry

# Iniciar cámara
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo acceder a la cámara")
    exit()

print("Sistema FaceAI iniciado")
print("Presiona ESC para salir")

resultados = []
contador = 0
# Registro inteligente de visitantes (seguimiento, panel, acciones A/B y CSV)
registro = VisitorRegistry(umbral_confianza=75.0)

try:
    while True:

        ret, frame = camara.read()

        if not ret:
            print("Error al capturar imagen")
            break

        contador += 1

        # Analizar cada 20 fotogramas para mejorar rendimiento
        if contador % 20 == 0:

            try:
                resultados = DeepFace.analyze(
                    img_path=frame,
                    actions=["age", "gender", "race", "emotion"],
                    detector_backend="opencv",
                    enforce_detection=False
                )

                if isinstance(resultados, dict):
                    resultados = [resultados]

                # Filtra falsos positivos sin rostro y actualiza el seguimiento de visitantes
                resultados = registro.actualizar_detecciones(resultados, frame.shape)

            except Exception as error:
                resultados = []
                registro.actualizar_detecciones([], frame.shape)
                print("Error de análisis:", error)

        # Dibujar resultados originales sobre el video
        for persona in resultados:

            rostro = persona.get("region", {})

            x = rostro.get("x", 0)
            y = rostro.get("y", 0)
            w = rostro.get("w", 0)
            h = rostro.get("h", 0)

            edad = persona.get("age", "N/A")
            genero = persona.get("dominant_gender", "N/A")
            raza = persona.get("dominant_race", "N/A")
            expresion = persona.get("dominant_emotion", "N/A")

            # Rectángulo del rostro
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Información
            textos = [
                f"Edad: {edad} | Genero: {genero}",
                f"Raza: {raza} | Expresion: {expresion}"
            ]

            posicion_y = max(y - 34, 20)
            for indice, texto in enumerate(textos):
                cv2.putText(
                    frame,
                    texto,
                    (x, posicion_y + (indice * 24)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # Agregar etiquetas de ID y panel lateral del registro de visitantes
        frame_con_panel = registro.dibujar_interfaz(frame)
        cv2.imshow("FaceAI - Analisis Facial", frame_con_panel)

        # Salir con ESC o al cerrar la ventana
        if cv2.waitKey(1) == 27 or cv2.getWindowProperty("FaceAI - Analisis Facial", cv2.WND_PROP_VISIBLE) < 1:
            break

finally:
    # Liberar recursos y exportar resumen de visitantes a CSV (sin guardar imágenes)
    camara.release()
    cv2.destroyAllWindows()
    ruta_csv = registro.exportar_csv()
    print(f"Registro de visitantes exportado en: {ruta_csv}")
