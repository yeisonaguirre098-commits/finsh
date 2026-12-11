/**
 * Módulo web: Registro Inteligente de Visitantes (visitor-registry.js)
 *
 * Replica en el navegador exactamente la misma lógica que modules/visitor_registry.py:
 * - Seguimiento por proximidad espacial (IoU + distancia entre centros) para no duplicar IDs.
 * - Umbral de confianza configurable (por defecto 75%) con estado "Indeterminado".
 * - Acciones diferenciadas A (Femenina) y B (Masculina) ejecutadas UNA sola vez por visitante.
 * - Exportación a CSV (UTF-8 con BOM para Excel) sin almacenar imágenes ni biometría.
 */

class WebVisitorRegistry {
  constructor({
    umbralConfianza = 75.0,
    maxAnalisisPerdidos = 4,
    maxMsSinVer = 4500,
    onAviso = null,
  } = {}) {
    this.umbralConfianza = umbralConfianza;
    this.maxAnalisisPerdidos = maxAnalisisPerdidos;
    this.maxMsSinVer = maxMsSinVer;
    this.onAviso = onAviso;

    this.siguienteId = 1;
    this.visitantes = [];
    this.estadisticas = {
      Femenina: 0,
      Masculina: 0,
    };

    this.audioCtx = null;
  }

  /** Desbloquea el contexto de audio tras un clic del usuario (requisito del navegador). */
  inicializarAudio() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) return;
    if (!this.audioCtx) {
      this.audioCtx = new AudioContextClass();
    }
    if (this.audioCtx.state === "suspended") {
      this.audioCtx.resume().catch(() => {});
    }
  }

  reiniciar() {
    this.siguienteId = 1;
    this.visitantes = [];
    this.estadisticas = { Femenina: 0, Masculina: 0 };
  }

  setUmbralConfianza(valor) {
    this.umbralConfianza = Number(valor);
  }

  static calcularIoU(a, b) {
    const ax2 = a.x + a.w;
    const ay2 = a.y + a.h;
    const bx2 = b.x + b.w;
    const by2 = b.y + b.h;

    const interX1 = Math.max(a.x, b.x);
    const interY1 = Math.max(a.y, b.y);
    const interX2 = Math.min(ax2, bx2);
    const interY2 = Math.min(ay2, by2);

    const interW = Math.max(0, interX2 - interX1);
    const interH = Math.max(0, interY2 - interY1);
    const interArea = interW * interH;

    const areaA = Math.max(1, a.w * a.h);
    const areaB = Math.max(1, b.w * b.h);
    const unionArea = areaA + areaB - interArea;

    return unionArea > 0 ? interArea / unionArea : 0;
  }

  static distanciaCentros(a, b) {
    const cxA = a.x + a.w / 2;
    const cyA = a.y + a.h / 2;
    const cxB = b.x + b.w / 2;
    const cyB = b.y + b.h / 2;
    return Math.hypot(cxA - cxB, cyA - cyB);
  }

  static formatearFecha(ts) {
    const d = new Date(ts);
    const pad = (n) => String(n).padStart(2, "0");
    return {
      fecha: `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`,
      hora: `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`,
    };
  }

  /**
   * Actualiza los visitantes activos con las detecciones del ciclo actual.
   * Cada detección tiene: { region: {x, y, w, h}, gender: "female"|"male", confidence: 0..100, age, emotion }
   */
  actualizarDetecciones(detecciones, now = Date.now()) {
    const activos = this.visitantes.filter((v) => v.activo);

    // 1. Generar pares candidatos por similitud espacial
    const candidatos = [];
    for (const v of activos) {
      detecciones.forEach((det, idx) => {
        const iou = WebVisitorRegistry.calcularIoU(v.region, det.region);
        const dist = WebVisitorRegistry.distanciaCentros(v.region, det.region);
        const tamRef = Math.max(v.region.w, det.region.w, 100);
        const distMax = Math.max(tamRef * 1.25, 130);

        if (iou >= 0.15 || dist <= distMax) {
          const puntaje = dist - iou * 150;
          candidatos.push({ puntaje, visitante: v, idx });
        }
      });
    }

    // 2. Emparejamiento 1 a 1 priorizando menor puntaje (mejor coincidencia)
    candidatos.sort((a, b) => a.puntaje - b.puntaje);
    const visitantesEmparejados = new Set();
    const deteccionesEmparejadas = new Set();

    for (const { visitante, idx } of candidatos) {
      if (visitantesEmparejados.has(visitante.id) || deteccionesEmparejadas.has(idx)) {
        continue;
      }

      const det = detecciones[idx];
      visitante.region = { ...det.region };
      visitante.lastSeen = now;
      visitante.analisisSinVer = 0;
      visitante.edad = det.age;
      visitante.emocion = det.emotion;
      this._evaluarClasificacionYAccion(visitante, det);

      visitantesEmparejados.add(visitante.id);
      deteccionesEmparejadas.add(idx);
    }

    // 3. Cerrar visitantes activos que salieron de cámara más allá de la tolerancia
    for (const v of activos) {
      if (!visitantesEmparejados.has(v.id)) {
        v.analisisSinVer += 1;
        const ausenteMs = now - v.lastSeen;
        if (v.analisisSinVer >= this.maxAnalisisPerdidos || ausenteMs >= this.maxMsSinVer) {
          v.activo = false;
        }
      }
    }

    // 4. Registrar nuevos visitantes para las detecciones no emparejadas
    detecciones.forEach((det, idx) => {
      if (deteccionesEmparejadas.has(idx)) return;

      const { fecha, hora } = WebVisitorRegistry.formatearFecha(now);
      const nuevo = {
        id: this.siguienteId++,
        fechaInicio: fecha,
        horaInicio: hora,
        firstSeen: now,
        lastSeen: now,
        region: { ...det.region },
        edad: det.age,
        emocion: det.emotion,
        estimacion: "Indeterminado",
        confianza: 0,
        historialConfianza: [],
        activo: true,
        accionEjecutada: false,
        analisisSinVer: 0,
      };

      this._evaluarClasificacionYAccion(nuevo, det);
      this.visitantes.push(nuevo);
    });

    return this.obtenerActivos();
  }

  _evaluarClasificacionYAccion(visitante, det) {
    const etiqueta = det.gender === "female" ? "Femenina" : det.gender === "male" ? "Masculina" : "Indeterminado";
    const confianza = Number(det.confidence || 0);

    if (!visitante.accionEjecutada) {
      if (confianza >= this.umbralConfianza && (etiqueta === "Femenina" || etiqueta === "Masculina")) {
        visitante.estimacion = etiqueta;
        visitante.confianza = Number(confianza.toFixed(2));
        visitante.historialConfianza.push(confianza);
        visitante.accionEjecutada = true;
        this.estadisticas[etiqueta] += 1;
        this._dispararAccion(visitante);
      } else {
        // Confianza baja: marcar Indeterminado y NO disparar ninguna acción
        visitante.estimacion = "Indeterminado";
        visitante.confianza = Number(confianza.toFixed(2));
      }
    } else if (etiqueta === visitante.estimacion && confianza > 0) {
      // La acción ya ocurrió una vez; solo refinamos el promedio de confianza
      visitante.historialConfianza.push(confianza);
      const prom =
        visitante.historialConfianza.reduce((acc, val) => acc + val, 0) /
        visitante.historialConfianza.length;
      visitante.confianza = Number(prom.toFixed(2));
    }
  }

  _dispararAccion(visitante) {
    if (visitante.estimacion === "Femenina") {
      // Acción A: tono agudo ascendente + aviso A
      this._reproducirTonos([
        { freq: 880, dur: 0.12 },
        { freq: 1100, dur: 0.16 },
      ]);
      if (this.onAviso) {
        this.onAviso({
          tipo: "A",
          texto: `AVISO A: Visitante ID #${visitante.id} - Femenina (${visitante.confianza.toFixed(1)}%)`,
        });
      }
    } else if (visitante.estimacion === "Masculina") {
      // Acción B: tono grave descendente + aviso B
      this._reproducirTonos([
        { freq: 440, dur: 0.12 },
        { freq: 330, dur: 0.16 },
      ]);
      if (this.onAviso) {
        this.onAviso({
          tipo: "B",
          texto: `AVISO B: Visitante ID #${visitante.id} - Masculina (${visitante.confianza.toFixed(1)}%)`,
        });
      }
    }
  }

  _reproducirTonos(tonos) {
    if (!this.audioCtx) return;
    let inicio = this.audioCtx.currentTime;

    for (const { freq, dur } of tonos) {
      const osc = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, inicio);

      gain.gain.setValueAtTime(0.001, inicio);
      gain.gain.exponentialRampToValueAtTime(0.18, inicio + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, inicio + dur);

      osc.connect(gain);
      gain.connect(this.audioCtx.destination);
      osc.start(inicio);
      osc.stop(inicio + dur);
      inicio += dur + 0.04;
    }
  }

  duracionSegundos(visitante, now = Date.now()) {
    const ref = visitante.activo ? now : visitante.lastSeen;
    return Math.max(0, (ref - visitante.firstSeen) / 1000);
  }

  obtenerActivos() {
    return this.visitantes.filter((v) => v.activo);
  }

  obtenerResumen() {
    const activos = this.obtenerActivos();
    const indeterminado = this.visitantes.filter((v) => v.estimacion === "Indeterminado").length;
    return {
      enPantalla: activos.length,
      acumuladoSesion: this.visitantes.length,
      femenina: this.estadisticas.Femenina,
      masculina: this.estadisticas.Masculina,
      indeterminado,
    };
  }

  cerrarSesion(now = Date.now()) {
    for (const v of this.visitantes) {
      if (v.activo) {
        v.lastSeen = now;
        v.activo = false;
      }
    }
  }

  /**
   * Genera y descarga el CSV de la sesión sin guardar imágenes de rostros.
   * Columnas: fecha, hora, id, estimacion, confianza, duracion_seg
   */
  exportarCSV() {
    const ahora = Date.now();
    const lineas = ["fecha,hora,id,estimacion,confianza,duracion_seg"];

    for (const v of this.visitantes) {
      const dur = this.duracionSegundos(v, ahora).toFixed(2);
      lineas.push(
        `${v.fechaInicio},${v.horaInicio},${v.id},${v.estimacion},${v.confianza.toFixed(2)},${dur}`
      );
    }

    // BOM UTF-8 (\uFEFF) para que Excel en Windows reconozca tildes correctamente
    const contenido = "\uFEFF" + lineas.join("\r\n");
    const blob = new Blob([contenido], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);

    const d = new Date(ahora);
    const pad = (n) => String(n).padStart(2, "0");
    const nombre = `visitantes_${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(
      d.getHours()
    )}${pad(d.getMinutes())}${pad(d.getSeconds())}.csv`;

    const enlace = document.createElement("a");
    enlace.href = url;
    enlace.download = nombre;
    document.body.appendChild(enlace);
    enlace.click();
    document.body.removeChild(enlace);
    URL.revokeObjectURL(url);

    return nombre;
  }
}

window.WebVisitorRegistry = WebVisitorRegistry;
