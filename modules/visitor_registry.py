"""
Módulo: Registro Inteligente de Visitantes (visitor_registry.py)

Encapsula toda la lógica nueva de seguimiento de rostros, estadísticas de sesión,
acciones diferenciadas (una sola vez por visitante), panel visual en pantalla y
exportación a CSV sin almacenar imágenes de rostros.
"""

from dataclasses import dataclass, field
from datetime import datetime
import csv
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# winsound viene incluido en la librería estándar de Python en Windows
try:
    import winsound
except ImportError:
    winsound = None


@dataclass
class VisitorRecord:
    """Representa a un visitante detectado durante su permanencia en cámara."""

    visitor_id: int
    fecha_inicio: str
    hora_inicio: str
    first_seen: float
    last_seen: float
    region: Dict[str, int]
    estimacion: str = "Indeterminado"   # "Femenina", "Masculina" o "Indeterminado"
    confianza: float = 0.0              # Porcentaje de 0 a 100
    activo: bool = True
    accion_ejecutada: bool = False      # Garantiza que la acción A/B se dispare UNA sola vez
    analisis_sin_ver: int = 0           # Ciclos de análisis consecutivos sin detectar este rostro
    ultimo_aviso: str = ""
    historial_confianza: List[float] = field(default_factory=list)

    def duracion_actual(self, now: Optional[float] = None) -> float:
        """Retorna el tiempo en cámara en segundos (en vivo si está activo, o final si ya salió)."""
        referencia = (now if now is not None else time.time()) if self.activo else self.last_seen
        return max(0.0, referencia - self.first_seen)


class VisitorRegistry:
    """
    Gestiona el seguimiento por proximidad espacial, conteo de visitantes,
    acciones diferenciadas por estimación de género, panel HUD y exportación CSV.
    """

    def __init__(
        self,
        umbral_confianza: float = 75.0,
        max_analisis_perdidos: int = 2,
        max_segundos_sin_ver: float = 6.0,
        carpeta_salida: str = "registros",
    ) -> None:
        # Umbral mínimo (%) de confianza de género para clasificar y disparar acción A/B
        self.umbral_confianza = umbral_confianza
        # Tolerancia antes de dar por salido a un rostro (evita cortes por un parpadeo o giro breve)
        self.max_analisis_perdidos = max_analisis_perdidos
        self.max_segundos_sin_ver = max_segundos_sin_ver
        self.carpeta_salida = carpeta_salida

        self._siguiente_id: int = 1
        self._visitantes: List[VisitorRecord] = []

        # Estadísticas acumuladas de la sesión (solo se incrementan una vez por visitante)
        self.estadisticas: Dict[str, int] = {
            "Femenina": 0,
            "Masculina": 0,
        }

        # Estado del aviso visual temporal en pantalla (Acción A o B)
        self._aviso_texto: str = ""
        self._aviso_color: Tuple[int, int, int] = (200, 200, 200)
        self._aviso_hasta: float = 0.0

    # ------------------------------------------------------------------
    # 1. Validación y extracción de datos desde DeepFace.analyze
    # ------------------------------------------------------------------
    @staticmethod
    def _es_rostro_valido(persona: Dict[str, Any], frame_shape: Tuple[int, ...]) -> bool:
        """
        Filtra el falso positivo de fotograma completo que devuelve DeepFace cuando
        enforce_detection=False y no existe ningún rostro real frente a la cámara.
        """
        face_conf = float(persona.get("face_confidence", 0.0) or 0.0)
        region = persona.get("region") or {}
        x = int(region.get("x", 0))
        y = int(region.get("y", 0))
        w = int(region.get("w", 0))
        h = int(region.get("h", 0))
        frame_h, frame_w = frame_shape[:2]

        if face_conf <= 0.0 or w <= 0 or h <= 0:
            return False

        # Cuando no hay rostro, DeepFace devuelve x=0, y=0, w=frame_w, h=frame_h
        if x == 0 and y == 0 and w >= frame_w - 2 and h >= frame_h - 2:
            return False

        return True

    @staticmethod
    def _extraer_genero_y_confianza(persona: Dict[str, Any]) -> Tuple[str, float]:
        """
        Extrae la presentación de género estimada ('Femenina'/'Masculina') y su
        confianza (0 a 100) a partir del diccionario devuelto por DeepFace.
        """
        scores = persona.get("gender")
        dominant = persona.get("dominant_gender")

        if isinstance(scores, dict) and scores:
            # Obtiene la etiqueta con mayor probabilidad reportada por el modelo
            mejor_clave = max(scores, key=lambda k: float(scores[k]))
            confianza = float(scores[mejor_clave])
            etiqueta = "Femenina" if mejor_clave.lower() == "woman" else "Masculina"
            return etiqueta, round(confianza, 2)

        # Respaldo si por alguna razón solo llegara dominant_gender sin diccionario
        if isinstance(dominant, str):
            etiqueta = "Femenina" if dominant.lower() == "woman" else "Masculina"
            return etiqueta, 0.0

        return "Indeterminado", 0.0

    # ------------------------------------------------------------------
    # 2. Métricas de seguimiento espacial (IoU y distancia entre centros)
    # ------------------------------------------------------------------
    @staticmethod
    def _calcular_iou(reg_a: Dict[str, int], reg_b: Dict[str, int]) -> float:
        """Calcula la Intersección sobre Unión (IoU) entre dos rectángulos faciales."""
        ax1, ay1 = reg_a["x"], reg_a["y"]
        ax2, ay2 = ax1 + reg_a["w"], ay1 + reg_a["h"]

        bx1, by1 = reg_b["x"], reg_b["y"]
        bx2, by2 = bx1 + reg_b["w"], by1 + reg_b["h"]

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = max(1, reg_a["w"] * reg_a["h"])
        area_b = max(1, reg_b["w"] * reg_b["h"])
        union_area = area_a + area_b - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    @staticmethod
    def _distancia_centros(reg_a: Dict[str, int], reg_b: Dict[str, int]) -> float:
        """Calcula la distancia euclidiana en píxeles entre los centros de dos rostros."""
        cx_a = reg_a["x"] + reg_a["w"] / 2.0
        cy_a = reg_a["y"] + reg_a["h"] / 2.0
        cx_b = reg_b["x"] + reg_b["w"] / 2.0
        cy_b = reg_b["y"] + reg_b["h"] / 2.0
        return math.hypot(cx_a - cx_b, cy_a - cy_b)

    # ------------------------------------------------------------------
    # 3. Actualización por cada ciclo de análisis de DeepFace
    # ------------------------------------------------------------------
    def actualizar_detecciones(
        self,
        resultados: List[Dict[str, Any]],
        frame_shape: Tuple[int, ...],
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Filtra rostros reales, asocia cada detección a visitantes activos para no
        duplicar el conteo, ejecuta acciones A/B una sola vez y cierra los rostros
        que ya salieron de cámara.

        Retorna únicamente los resultados válidos (con rostro real) para que main.py
        siga dibujando sus recuadros originales sin falsos positivos.
        """
        ahora = now if now is not None else time.time()

        # Filtrar únicamente detecciones reales de rostro
        detecciones_validas = [
            p for p in resultados if self._es_rostro_valido(p, frame_shape)
        ]

        activos = [v for v in self._visitantes if v.activo]

        # Construir pares candidatos (visitante_activo, indice_deteccion) por similitud espacial
        candidatos: List[Tuple[float, VisitorRecord, int]] = []
        for visitante in activos:
            for idx, persona in enumerate(detecciones_validas):
                reg = self._normalizar_region(persona.get("region", {}))
                iou = self._calcular_iou(visitante.region, reg)
                dist = self._distancia_centros(visitante.region, reg)
                tam_ref = max(visitante.region["w"], reg["w"], 100)
                dist_maxima = max(tam_ref * 1.25, 130.0)

                # Se considera candidato si hay solapamiento o su centro está cerca
                if iou >= 0.15 or dist <= dist_maxima:
                    # Menor puntaje = mejor coincidencia
                    puntaje = dist - (iou * 150.0)
                    candidatos.append((puntaje, visitante, idx))

        # Asignación 1 a 1 priorizando las coincidencias más cercanas
        candidatos.sort(key=lambda item: item[0])
        visitantes_emparejados = set()
        detecciones_emparejadas = set()

        for _, visitante, idx in candidatos:
            if visitante.visitor_id in visitantes_emparejados or idx in detecciones_emparejadas:
                continue

            persona = detecciones_validas[idx]
            visitante.region = self._normalizar_region(persona.get("region", {}))
            visitante.last_seen = ahora
            visitante.analisis_sin_ver = 0
            self._actualizar_clasificacion_y_accion(visitante, persona, ahora)

            visitantes_emparejados.add(visitante.visitor_id)
            detecciones_emparejadas.add(idx)

        # Marcar visitantes activos que no aparecieron en este análisis
        for visitante in activos:
            if visitante.visitor_id not in visitantes_emparejados:
                visitante.analisis_sin_ver += 1
                tiempo_ausente = ahora - visitante.last_seen
                if (
                    visitante.analisis_sin_ver >= self.max_analisis_perdidos
                    or tiempo_ausente >= self.max_segundos_sin_ver
                ):
                    visitante.activo = False

        # Registrar nuevos visitantes para las detecciones que no correspondían a nadie activo
        for idx, persona in enumerate(detecciones_validas):
            if idx in detecciones_emparejadas:
                continue

            momento = datetime.fromtimestamp(ahora)
            nuevo = VisitorRecord(
                visitor_id=self._siguiente_id,
                fecha_inicio=momento.strftime("%Y-%m-%d"),
                hora_inicio=momento.strftime("%H:%M:%S"),
                first_seen=ahora,
                last_seen=ahora,
                region=self._normalizar_region(persona.get("region", {})),
            )
            self._siguiente_id += 1
            self._actualizar_clasificacion_y_accion(nuevo, persona, ahora)
            self._visitantes.append(nuevo)

        return detecciones_validas

    def _actualizar_clasificacion_y_accion(
        self,
        visitante: VisitorRecord,
        persona: Dict[str, Any],
        ahora: float,
    ) -> None:
        """
        Evalúa la estimación de género y su confianza:
        - Si la confianza es baja (< umbral_confianza) y aún no se ha confirmado,
          marca 'Indeterminado' y NO ejecuta acción A ni B.
        - Si la confianza supera el umbral y la acción NO se ha ejecutado todavía,
          confirma la categoría, suma a la estadística y dispara la acción UNA sola vez.
        """
        etiqueta, confianza = self._extraer_genero_y_confianza(persona)

        if not visitante.accion_ejecutada:
            if confianza >= self.umbral_confianza and etiqueta in ("Femenina", "Masculina"):
                visitante.estimacion = etiqueta
                visitante.confianza = confianza
                visitante.historial_confianza.append(confianza)
                visitante.accion_ejecutada = True
                self.estadisticas[etiqueta] += 1
                self._disparar_accion(visitante, ahora)
            else:
                # Confianza insuficiente: se marca indeterminado sin disparar acciones
                visitante.estimacion = "Indeterminado"
                visitante.confianza = confianza
        else:
            # Si la acción ya fue ejecutada, NO se repite; solo refinamos la confianza mostrada
            if etiqueta == visitante.estimacion and confianza > 0:
                visitante.historial_confianza.append(confianza)
                visitante.confianza = round(
                    sum(visitante.historial_confianza) / len(visitante.historial_confianza),
                    2,
                )

    def _disparar_accion(self, visitante: VisitorRecord, ahora: float) -> None:
        """Ejecuta el sonido y aviso visual A (Femenina) o B (Masculina) sin bloquear el video."""
        if visitante.estimacion == "Femenina":
            self._aviso_texto = f"AVISO A: ID #{visitante.visitor_id} - Femenina ({visitante.confianza:.1f}%)"
            self._aviso_color = (220, 110, 255)  # Magenta suave (BGR)
            self._aviso_hasta = ahora + 3.5
            visitante.ultimo_aviso = "Aviso A"
            print(f"[Registro] {self._aviso_texto}")
            self._reproducir_sonido_async([(880, 120), (1100, 160)])
        elif visitante.estimacion == "Masculina":
            self._aviso_texto = f"AVISO B: ID #{visitante.visitor_id} - Masculina ({visitante.confianza:.1f}%)"
            self._aviso_color = (255, 200, 80)   # Cyan/Azul claro (BGR)
            self._aviso_hasta = ahora + 3.5
            visitante.ultimo_aviso = "Aviso B"
            print(f"[Registro] {self._aviso_texto}")
            self._reproducir_sonido_async([(440, 120), (330, 160)])

    @staticmethod
    def _reproducir_sonido_async(tonos: List[Tuple[int, int]]) -> None:
        """Reproduce tonos en un hilo secundario para no pausar los fotogramas de OpenCV."""
        if winsound is None:
            return

        def _worker() -> None:
            for frecuencia, duracion_ms in tonos:
                try:
                    winsound.Beep(frecuencia, duracion_ms)
                except RuntimeError:
                    # En equipos sin altavoz habilitado o sesión sin audio, falla sin romper la app
                    break

        threading.Thread(target=_worker, daemon=True).start()

    @staticmethod
    def _normalizar_region(region: Dict[str, Any]) -> Dict[str, int]:
        return {
            "x": int(region.get("x", 0)),
            "y": int(region.get("y", 0)),
            "w": int(region.get("w", 0)),
            "h": int(region.get("h", 0)),
        }

    # ------------------------------------------------------------------
    # 4. Panel informativo y etiquetas en cámara (OpenCV + NumPy)
    # ------------------------------------------------------------------
    def obtener_activos(self) -> List[VisitorRecord]:
        return [v for v in self._visitantes if v.activo]

    def obtener_resumen(self) -> Dict[str, int]:
        """Retorna los contadores principales de la sesión."""
        activos = self.obtener_activos()
        indeterminados = sum(1 for v in self._visitantes if v.estimacion == "Indeterminado")
        return {
            "en_pantalla": len(activos),
            "acumulado_sesion": len(self._visitantes),
            "femenina": self.estadisticas["Femenina"],
            "masculina": self.estadisticas["Masculina"],
            "indeterminado": indeterminados,
        }

    def dibujar_interfaz(self, frame: np.ndarray, now: Optional[float] = None) -> np.ndarray:
        """
        Agrega una etiqueta discreta de ID sobre cada rostro activo y adjunta un
        panel lateral oscuro a la derecha con los contadores, estadísticas y detalle
        de cada visitante (ID, presentación estimada, confianza y tiempo en cámara).
        """
        ahora = now if now is not None else time.time()
        activos = self.obtener_activos()
        resumen = self.obtener_resumen()

        # 1. Etiqueta de ID debajo de cada rostro activo para vincularlo con el panel
        for v in activos:
            x = v.region["x"]
            y = v.region["y"]
            h = v.region["h"]
            etiqueta_id = f"ID #{v.visitor_id} | {v.estimacion} ({v.confianza:.0f}%)"
            color_id = self._color_por_estimacion(v.estimacion)
            pos_y = min(frame.shape[0] - 10, y + h + 20)
            cv2.putText(
                frame,
                etiqueta_id,
                (max(5, x), pos_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color_id,
                2,
            )

        # 2. Panel lateral derecho (no tapa el video original)
        alto = frame.shape[0]
        ancho_panel = 330
        panel = np.full((alto, ancho_panel, 3), (28, 30, 36), dtype=np.uint8)

        # Encabezado del panel
        cv2.rectangle(panel, (0, 0), (ancho_panel, 44), (48, 54, 68), -1)
        cv2.putText(
            panel,
            "REGISTRO DE VISITANTES",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )

        # Contadores principales
        y_cursor = 72
        cv2.putText(
            panel,
            f"En pantalla: {resumen['en_pantalla']}",
            (14, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (120, 255, 160),
            2,
        )
        y_cursor += 26
        cv2.putText(
            panel,
            f"Acumulado sesion: {resumen['acumulado_sesion']}",
            (14, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )

        # Bloque de estadísticas diferenciadas
        y_cursor += 22
        cv2.line(panel, (12, y_cursor), (ancho_panel - 12, y_cursor), (70, 76, 92), 1)
        y_cursor += 24
        cv2.putText(
            panel,
            f"Femenina (Aviso A): {resumen['femenina']}",
            (14, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 110, 255),
            1,
        )
        y_cursor += 22
        cv2.putText(
            panel,
            f"Masculina (Aviso B): {resumen['masculina']}",
            (14, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 200, 80),
            1,
        )
        y_cursor += 22
        cv2.putText(
            panel,
            f"Indeterminado (<{self.umbral_confianza:.0f}%): {resumen['indeterminado']}",
            (14, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (180, 180, 180),
            1,
        )

        # Banner de aviso temporal cuando se dispara Acción A o Acción B
        y_cursor += 16
        if ahora <= self._aviso_hasta and self._aviso_texto:
            cv2.rectangle(panel, (10, y_cursor), (ancho_panel - 10, y_cursor + 32), self._aviso_color, -1)
            cv2.putText(
                panel,
                self._aviso_texto[:36],
                (16, y_cursor + 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (20, 20, 20),
                1,
            )
            y_cursor += 44
        else:
            y_cursor += 8

        # Lista de rostros activos actualmente en cámara
        cv2.line(panel, (12, y_cursor), (ancho_panel - 12, y_cursor), (70, 76, 92), 1)
        y_cursor += 24
        cv2.putText(
            panel,
            "ROSTROS EN CAMARA",
            (14, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (200, 210, 230),
            1,
        )
        y_cursor += 22

        if not activos:
            cv2.putText(
                panel,
                "Sin rostros detectados",
                (14, y_cursor),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (145, 150, 165),
                1,
            )
        else:
            for v in activos:
                # Evita desbordar la parte inferior del panel si hay muchos rostros
                if y_cursor > alto - 58:
                    cv2.putText(
                        panel,
                        "...",
                        (14, y_cursor),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (180, 180, 180),
                        1,
                    )
                    break

                color_est = self._color_por_estimacion(v.estimacion)
                duracion = v.duracion_actual(ahora)
                cv2.putText(
                    panel,
                    f"ID #{v.visitor_id} - {v.estimacion}",
                    (14, y_cursor),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    color_est,
                    1,
                )
                y_cursor += 19
                cv2.putText(
                    panel,
                    f"   Conf: {v.confianza:.1f}% | Tiempo: {duracion:.1f}s",
                    (14, y_cursor),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (220, 225, 235),
                    1,
                )
                y_cursor += 24

        # Pie del panel
        cv2.putText(
            panel,
            "ESC: salir y exportar CSV",
            (14, alto - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (150, 160, 175),
            1,
        )

        return np.hstack((frame, panel))

    @staticmethod
    def _color_por_estimacion(estimacion: str) -> Tuple[int, int, int]:
        if estimacion == "Femenina":
            return (220, 110, 255)
        if estimacion == "Masculina":
            return (255, 200, 80)
        return (120, 220, 255)  # Amarillo suave para indeterminado

    # ------------------------------------------------------------------
    # 5. Cierre de sesión y exportación CSV (sin guardar imágenes)
    # ------------------------------------------------------------------
    def cerrar_sesion(self, now: Optional[float] = None) -> None:
        """Cierra los registros aún activos para congelar su duración final."""
        ahora = now if now is not None else time.time()
        for v in self._visitantes:
            if v.activo:
                v.last_seen = ahora
                v.activo = False

    def exportar_csv(self, ruta_archivo: Optional[str] = None) -> str:
        """
        Exporta todos los visitantes de la sesión a un archivo CSV con columnas:
        fecha, hora, id, estimacion, confianza, duracion_seg.
        No guarda ninguna imagen ni dato biométrico.
        """
        self.cerrar_sesion()

        if ruta_archivo is None:
            os.makedirs(self.carpeta_salida, exist_ok=True)
            marca = datetime.now().strftime("%Y%m%d_%H%M%S")
            ruta_archivo = os.path.join(self.carpeta_salida, f"visitantes_{marca}.csv")
        else:
            carpeta = os.path.dirname(ruta_archivo)
            if carpeta:
                os.makedirs(carpeta, exist_ok=True)

        # utf-8-sig facilita que Excel en Windows muestre bien las tildes
        with open(ruta_archivo, mode="w", newline="", encoding="utf-8-sig") as archivo:
            escritor = csv.writer(archivo)
            escritor.writerow(["fecha", "hora", "id", "estimacion", "confianza", "duracion_seg"])

            for v in self._visitantes:
                escritor.writerow(
                    [
                        v.fecha_inicio,
                        v.hora_inicio,
                        v.visitor_id,
                        v.estimacion,
                        f"{v.confianza:.2f}",
                        f"{v.duracion_actual():.2f}",
                    ]
                )

        return ruta_archivo
