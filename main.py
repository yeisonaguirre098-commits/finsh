
import cv2
from deepface import DeepFace

# Iniciar cámara
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo acceder a la cámara")
    exit()

print("Sistema FaceAI iniciado")
print("Presiona ESC para salir")

resultados = []
contador = 0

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

        except Exception as error:
            resultados = []
            print("Error de análisis:", error)

    # Dibujar resultados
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

    cv2.imshow("FaceAI - Analisis Facial", frame)

    # Salir con ESC
    if cv2.waitKey(1) == 27:
        break

# Liberar recursos
camara.release()
cv2.destroyAllWindows()
