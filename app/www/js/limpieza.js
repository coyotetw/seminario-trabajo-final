// Limpieza de voz y golpes — gemelo de src/limpiar_voz.py (mismo detector con el que se armó el
// conjunto de entrenamiento de la Versión 4). Cualquier cambio acá se replica en Python.
//
// Segundo a segundo mide cuánto sube y baja la energía de 1000–4000 Hz (banda de la voz) en ventanas
// de 32 ms (desvío en dB). El zumbido es parejo (2–3 dB); la voz y los golpes lo hacen saltar (≥ 7 dB).
//   Inicio: hasta el último segundo activo de los primeros 25 s, + 2 s de margen (mínimo 10 s).
//   Final: desde el primer segundo activo de los últimos 15 s, − 1 s (mínimo 2 s).
//   Si hay voz en el medio y queda un tramo limpio de 30 s o más, se usa ese tramo.
// Los mínimos (10 s / 2 s) son solo para armar el conjunto de entrenamiento: para analizar un audio
// nuevo se usa { minimos: false } y solo se corta donde se detecta voz o golpes.
// Después completa el minuto repitiendo el tramo limpio, con fundido de 0,5 s en cada empalme.

const SR = 16000, N = 512, HOP = 256, UMBRAL = 7, MIN_INICIO = 10, MARGEN = 2, FUNDIDO = 0.5;
const K0 = Math.ceil(1000 / (SR / N)), K1 = Math.ceil(4000 / (SR / N));   // bins 1000 ≤ f < 4000 Hz

// ventana de Hann periódica, como scipy.signal.stft
const HANN = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N));
const BITREV = (() => {
  const r = new Uint32Array(N), bits = Math.log2(N);
  for (let i = 0; i < N; i++) { let x = i, y = 0; for (let b = 0; b < bits; b++) { y = (y << 1) | (x & 1); x >>= 1; } r[i] = y; }
  return r;
})();

function energiaBanda(frame) {
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let i = 0; i < N; i++) re[BITREV[i]] = frame[i] * HANN[i];
  for (let size = 2; size <= N; size <<= 1) {
    const half = size >> 1, ang = (-2 * Math.PI) / size;
    for (let j = 0; j < half; j++) {
      const wr = Math.cos(ang * j), wi = Math.sin(ang * j);
      for (let s = j; s < N; s += size) {
        const t = s + half, tr = wr * re[t] - wi * im[t], ti = wr * im[t] + wi * re[t];
        re[t] = re[s] - tr; im[t] = im[s] - ti; re[s] += tr; im[s] += ti;
      }
    }
  }
  let e = 0;
  for (let k = K0; k < K1; k++) e += re[k] * re[k] + im[k] * im[k];
  return e;
}

// Desvío (dB) de la energía de la banda de la voz, por segundo. Igual que scipy.signal.stft
// (boundary='zeros', padded=True): la señal se rellena con N/2 ceros a cada lado y cada ventana
// se asigna al segundo de su centro.
export function actividad(x) {
  const n = Math.floor(x.length / SR);
  const largo = x.length + N;
  const total = largo <= N ? N : N + Math.ceil((largo - N) / HOP) * HOP;
  const xp = new Float64Array(total);
  xp.set(x, N / 2);
  const suma = new Float64Array(n), suma2 = new Float64Array(n), cuenta = new Float64Array(n);
  const frame = new Float64Array(N);
  for (let i = 0, ini = 0; ini + N <= total; i++, ini += HOP) {
    const s = Math.floor((i * HOP) / SR);
    if (s >= n) break;
    for (let j = 0; j < N; j++) frame[j] = xp[ini + j];
    // la escala de scipy (1/Σventana) es una constante: no cambia el desvío en dB
    const e = 10 * Math.log10(energiaBanda(frame) / (HANN.reduce((a, b) => a + b, 0) ** 2) + 1e-15);
    suma[s] += e; suma2[s] += e * e; cuenta[s]++;
  }
  return Array.from({ length: n }, (_, s) => {
    const m = suma[s] / cuenta[s];
    return Math.sqrt(Math.max(0, suma2[s] / cuenta[s] - m * m));
  });
}

export function cortes(x, { minimos = true } = {}) {
  const act = actividad(x).map(v => v >= UMBRAL), n = act.length;
  const ini = [];
  for (let i = 0; i < Math.min(25, n); i++) if (act[i]) ini.push(i);
  let inicio = ini.length ? Math.min(n, ini[ini.length - 1] + 1 + MARGEN) : 0;
  let primero = -1;
  for (let i = Math.max(inicio, n - 15); i < n; i++) if (act[i]) { primero = i; break; }
  let fin = primero >= 0 ? primero - 1 : n;
  if (minimos) { inicio = Math.max(MIN_INICIO, inicio); fin = Math.min(n - 2, fin); }   // solo para entrenar
  const medio = [];
  for (let i = inicio; i < fin; i++) if (act[i]) medio.push(i);
  if (medio.length) {
    const bordes = [inicio - 1, ...medio, fin];
    let mejor = null;
    for (let i = 0; i < bordes.length - 1; i++) {
      const t = [bordes[i] + 2, bordes[i + 1] - 1];
      if (!mejor || t[1] - t[0] > mejor[1] - mejor[0]) mejor = t;
    }
    if (mejor[1] - mejor[0] >= 30) return { inicio: mejor[0], fin: mejor[1], medio: [] };
  }
  return { inicio, fin, medio };
}

function completar(base, dur = 60) {
  const n = dur * SR, f = Math.round(FUNDIDO * SR);
  let y = Float32Array.from(base);
  while (y.length < n) {
    const z = new Float32Array(y.length - f + base.length);
    z.set(y.subarray(0, y.length - f));
    for (let i = 0; i < f; i++) {
      const r = f > 1 ? i / (f - 1) : 1;
      z[y.length - f + i] = y[y.length - f + i] * (1 - r) + base[i] * r;
    }
    z.set(base.subarray(f), y.length);
    y = z;
  }
  return y.subarray(0, n);
}

// Devuelve { x: audio limpio de 60 s (o null si quedan menos de 10 s), inicio, fin, limpio, duracion, medio }.
export function limpiar(x, opciones = {}) {
  const { inicio, fin, medio } = cortes(x, opciones);
  const info = { inicio, fin, limpio: Math.max(0, fin - inicio), duracion: x.length / SR, medio };
  if (fin - inicio < 10) return { x: null, ...info };
  return { x: completar(x.subarray(inicio * SR, fin * SR)), ...info };
}
