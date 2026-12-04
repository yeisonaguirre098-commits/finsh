
from deepface import DeepFace

class FaceAnalysis:

    def analyze(self, frame):

        try:
            result = DeepFace.analyze(
                img_path=frame,
                actions=["age", "gender", "race", "emotion"],
                detector_backend="opencv",
                enforce_detection=False
            )

            if isinstance(result, dict):
                result = [result]

            return result

        except Exception as error:
            print("Error en el análisis:", error)
            return []
