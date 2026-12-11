/**
 * Controlador principal de la interfaz web (app.js)
 * Carga los modelos de face-api en el navegador, gestiona la cámara web
 * (getUserMedia), dibuja los resultados y sincroniza el panel de visitantes.
 */

const MODEL_URL = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/model/";

const TRADUCCION_EMOCION = {
  neutral: "neutral",
  happy: "feliz",
  sad: "triste",
  angry: "enojado",
  fearful: "miedo",
  disgusted: "disgusto",
  surprised: "sorpresa",
};

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const placeholder = document.getElementById("placeholder");
const statusBadge = document.getElementById("statusBadge");

const btnStart = document.getElementById("btnStart");
const btnStop = document.getElementById("btnStop");
const btnExport = document.getElementById("btnExport");
const btnReset = document.getElementById("btnReset");
const thresholdInput = document.getElementById("thresholdInput");
const thresholdLabel = document.getElementById("thresholdLabel");

const kpiLive = document.getElementById("kpiLive");
const kpiTotal = document.getElementById("kpiTotal");
const statFemale = document.getElementById("statFemale");
const statMale = document.getElementById("statMale");
const statUnknown = document.getElementById("statUnknown");
const alertBanner = document.getElementById("alertBanner");
const facesList = document.getElementById("facesList");
const historyBody = document.getElementById("historyBody");

let modelosCargados = false;
let stream = null;
let analizando = false;
let intervaloAnalisis = null;
let rafDibujo = null;
let timerAviso = null;

const registro = new WebVisitorRegistry({
  umbralConfianza: Number(thresholdInput.value),
  onAviso: ({ tipo, texto }) => mostrarAviso(tipo, texto),
});

function setEstado(texto, clase = "") {
  statusBadge.textContent = texto;
  statusBadge.className = `badge badge-status ${clase}`.trim();
}

function mostrarAviso(tipo, texto) {
  alertBanner.textContent = texto;
  alertBanner.className = `alert-banner ${tipo === "A" ? "aviso-a" : "aviso-b"}`;
  clearTimeout(timerAviso);
  timerAviso = setTimeout(() => {
    alertBanner.textContent = "Esperando nuevo visitante con confianza suficiente...";
    alertBanner.className = "alert-banner";
  }, 4000);
}

async function cargarModelos() {
  try {
    setEstado("Cargando modelos IA...", "");
    await Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
      faceapi.nets.ageGenderNet.loadFromUri(MODEL_URL),
      faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL),
    ]);
    modelosCargados = true;
    btnStart.disabled = false;
    setEstado("Modelos listos", "ready");
  } catch (err) {
    console.error("Error cargando modelos:", err);
    setEstado("Error al cargar modelos", "error");
    placeholder.innerHTML =
      "<strong>No se pudieron cargar los modelos de IA.</strong><p>Verifica tu conexión a internet y recarga la página.</p>";
  }
}

async function iniciarCamara() {
  if (!modelosCargados) return;
  registro.inicializarAudio();

  try {
    setEstado("Solicitando cámara...", "");
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    overlay.width = video.videoWidth || 640;
    overlay.height = video.videoHeight || 480;
    video.parentElement.style.aspectRatio = `${overlay.width} / ${overlay.height}`;
    placeholder.classList.add("hidden");

    btnStart.disabled = true;
    btnStop.disabled = false;
    btnExport.disabled = false;
    setEstado("Analizando en vivo", "running");

    // Ejecutar inferencia cada 400 ms para mantener el video fluido
    intervaloAnalisis = setInterval(ejecutarAnalisis, 400);
    // Dibujar HUD y cronómetro de duración de forma fluida
    rafDibujo = requestAnimationFrame(bucleRender);
  } catch (err) {
    console.error("Error de cámara:", err);
    setEstado("Sin acceso a cámara", "error");
    placeholder.classList.remove("hidden");
    placeholder.innerHTML =
      "<strong>No se pudo acceder a la cámara.</strong><p>Otorga el permiso de cámara en tu navegador (en Vercel se habilita automáticamente sobre HTTPS).</p>";
  }
}

function detenerCamara({ exportar = true } = {}) {
  if (intervaloAnalisis) {
    clearInterval(intervaloAnalisis);
    intervaloAnalisis = null;
  }
  if (rafDibujo) {
    cancelAnimationFrame(rafDibujo);
    rafDibujo = null;
  }
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  placeholder.classList.remove("hidden");
  placeholder.innerHTML =
    "<strong>Cámara detenida</strong><p>Presiona <em>Iniciar cámara</em> para comenzar una nueva captura.</p>";

  registro.cerrarSesion();
  actualizarPanel();

  if (exportar) {
    const nombre = registro.exportarCSV();
    setEstado(`CSV exportado (${nombre})`, "ready");
  } else {
    setEstado("Modelos listos", "ready");
  }

  btnStart.disabled = false;
  btnStop.disabled = true;
}

async function ejecutarAnalisis() {
  if (analizando || !stream || video.readyState < 2) return;
  analizando = true;

  try {
    const opciones = new faceapi.TinyFaceDetectorOptions({
      inputSize: 320,
      scoreThreshold: 0.5,
    });

    const resultados = await faceapi
      .detectAllFaces(video, opciones)
      .withFaceExpressions()
      .withAgeAndGender();

    const detecciones = resultados.map((item) => {
      const { x, y, width, height } = item.detection.box;
      const emociones = item.expressions || {};
      const emocionDominante = Object.keys(emociones).reduce(
        (mejor, actual) => (emociones[actual] > (emociones[mejor] || 0) ? actual : mejor),
        "neutral"
      );

      return {
        region: {
          x: Math.round(x),
          y: Math.round(y),
          w: Math.round(width),
          h: Math.round(height),
        },
        gender: item.gender,
        confidence: (item.genderProbability || 0) * 100,
        age: Math.round(item.age || 0),
        emotion: TRADUCCION_EMOCION[emocionDominante] || emocionDominante,
      };
    });

    registro.actualizarDetecciones(detecciones);
  } catch (err) {
    console.error("Error durante el análisis:", err);
  } finally {
    analizando = false;
  }
}

function colorPorEstimacion(estimacion) {
  if (estimacion === "Femenina") return "#e879f9";
  if (estimacion === "Masculina") return "#38bdf8";
  return "#facc15";
}

function dibujarCajas() {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const activos = registro.obtenerActivos();

  for (const v of activos) {
    const { x, y, w, h } = v.region;
    const colorEst = colorPorEstimacion(v.estimacion);

    // Rectángulo principal verde (conserva estilo original de main.py)
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 3;
    ctx.strokeRect(x, y, w, h);

    // Etiqueta superior: Edad y Expresión
    const textoSuperior = `Edad: ${v.edad ?? "N/A"} | Exp: ${v.emocion ?? "N/A"}`;
    ctx.font = "600 14px Segoe UI, sans-serif";
    const anchoSup = ctx.measureText(textoSuperior).width + 12;
    const posYSup = Math.max(24, y - 8);
    ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
    ctx.fillRect(x, posYSup - 18, anchoSup, 22);
    ctx.fillStyle = "#86efac";
    ctx.fillText(textoSuperior, x + 6, posYSup - 2);

    // Etiqueta inferior: ID + Estimación + Confianza
    const textoInferior = `ID #${v.id} | ${v.estimacion} (${v.confianza.toFixed(1)}%)`;
    const anchoInf = ctx.measureText(textoInferior).width + 12;
    const posYInf = Math.min(overlay.height - 6, y + h + 22);
    ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
    ctx.fillRect(x, posYInf - 18, anchoInf, 22);
    ctx.fillStyle = colorEst;
    ctx.fillText(textoInferior, x + 6, posYInf - 2);
  }
}

function actualizarPanel() {
  const ahora = Date.now();
  const resumen = registro.obtenerResumen();
  const activos = registro.obtenerActivos();

  kpiLive.textContent = resumen.enPantalla;
  kpiTotal.textContent = resumen.acumuladoSesion;
  statFemale.textContent = resumen.femenina;
  statMale.textContent = resumen.masculina;
  statUnknown.textContent = resumen.indeterminado;

  // Lista de rostros activos
  if (activos.length === 0) {
    facesList.innerHTML = '<div class="empty-msg">Sin rostros detectados en pantalla</div>';
  } else {
    facesList.innerHTML = activos
      .map((v) => {
        const clase = v.estimacion.toLowerCase();
        const dur = registro.duracionSegundos(v, ahora).toFixed(1);
        return `
          <div class="face-item ${clase}">
            <div class="face-item-top">
              <span>ID #${v.id} · ${v.estimacion}</span>
              <span>${dur}s</span>
            </div>
            <div class="face-item-meta">
              <span>Confianza: ${v.confianza.toFixed(1)}%</span>
              <span>Edad ~${v.edad ?? "N/A"} · ${v.emocion ?? "N/A"}</span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // Historial reciente de la sesión (preview del CSV)
  if (registro.visitantes.length === 0) {
    historyBody.innerHTML = '<tr><td colspan="5" style="color:#94a3b8;text-align:center;">Sin registros todavía</td></tr>';
  } else {
    historyBody.innerHTML = [...registro.visitantes]
      .reverse()
      .map((v) => {
        const dur = registro.duracionSegundos(v, ahora).toFixed(1);
        const estado = v.activo ? "En cámara" : `${dur}s`;
        return `
          <tr>
            <td>#${v.id}</td>
            <td>${v.horaInicio}</td>
            <td>${v.estimacion}</td>
            <td>${v.confianza.toFixed(1)}%</td>
            <td>${estado}</td>
          </tr>
        `;
      })
      .join("");
  }
}

function bucleRender() {
  if (!stream) return;
  dibujarCajas();
  actualizarPanel();
  rafDibujo = requestAnimationFrame(bucleRender);
}

// Eventos de controles
btnStart.addEventListener("click", iniciarCamara);
btnStop.addEventListener("click", () => detenerCamara({ exportar: true }));
btnExport.addEventListener("click", () => {
  const nombre = registro.exportarCSV();
  setEstado(`CSV exportado (${nombre})`, "ready");
});
btnReset.addEventListener("click", () => {
  registro.reiniciar();
  actualizarPanel();
  alertBanner.textContent = "Sesión reiniciada. Esperando rostros...";
  alertBanner.className = "alert-banner";
});
thresholdInput.addEventListener("input", (e) => {
  const val = Number(e.target.value);
  thresholdLabel.textContent = `${val}%`;
  registro.setUmbralConfianza(val);
});

// Inicio automático de carga de modelos
cargarModelos();
