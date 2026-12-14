// bee_features v1 — gemelo exacto de src/bee_features.py (ver especificación allí).
// Cualquier cambio acá se replica en Python y se verifica con src/experimentos/paridad_features.py.

export const SR = 16000;
const N_FFT = 1024, HOP = 512, MAX_SEG = 60, EPS = 1e-10;
const BANDAS = [[0, 120], [120, 180], [180, 285], [285, 410], [410, 500],
  [500, 700], [700, 1000], [1000, 2000], [2000, 4000], [4000, 8000]];
const N_MELS = 40, MEL_FMIN = 50, MEL_FMAX = 4000, N_MFCC = 13;
const MOD_BANDAS = [[0.25, 2.0], [2.0, 6.0], [6.0, 15.0]];
export const VERSION = 'bee_features_v1';

const fmtNum = v => (Number.isInteger(v) ? v.toFixed(1) : String(v));
export const NOMBRES = [
  ...BANDAS.map(([lo, hi]) => `banda_${lo}_${hi}`),
  'ratio_rugido_normal', 'ratio_viento', 'ratio_alta_baja',
  'centroide_media', 'centroide_desvio', 'ancho_banda', 'rolloff85', 'planitud',
  'rms_cv', 'rms_p95_p50',
  ...Array.from({ length: N_MFCC }, (_, k) => `mfcc${k + 1}_media`),
  ...Array.from({ length: N_MFCC }, (_, k) => `mfcc${k + 1}_desvio`),
  ...MOD_BANDAS.map(([lo, hi]) => `mod_${fmtNum(lo)}_${fmtNum(hi)}`),
];

const NB = N_FFT / 2 + 1;
const FREQS = Float64Array.from({ length: NB }, (_, k) => (k * SR) / N_FFT);
const HANN = Float64Array.from({ length: N_FFT }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT));
const hzAMel = f => 2595 * Math.log10(1 + f / 700);
const melAHz = m => 700 * (10 ** (m / 2595) - 1);

const W_MEL = (() => {
  const a = hzAMel(MEL_FMIN), b = hzAMel(MEL_FMAX);
  const pts = Array.from({ length: N_MELS + 2 }, (_, i) => melAHz(a + ((b - a) * i) / (N_MELS + 1)));
  return Array.from({ length: N_MELS }, (_, m) => {
    const [izq, cen, der] = [pts[m], pts[m + 1], pts[m + 2]];
    return Float64Array.from(FREQS, f => Math.max(0, Math.min((f - izq) / (cen - izq), (der - f) / (der - cen))));
  });
})();

const DCT = Array.from({ length: N_MELS }, (_, k) => {
  const s = k === 0 ? Math.sqrt(1 / N_MELS) : Math.sqrt(2 / N_MELS);
  return Float64Array.from({ length: N_MELS }, (_, i) => s * Math.cos((Math.PI * k * (2 * i + 1)) / (2 * N_MELS)));
});

// FFT radix-2 in situ (N potencia de 2)
const BITREV = (() => {
  const r = new Uint32Array(N_FFT), bits = Math.log2(N_FFT);
  for (let i = 0; i < N_FFT; i++) { let x = i, y = 0; for (let b = 0; b < bits; b++) { y = (y << 1) | (x & 1); x >>= 1; } r[i] = y; }
  return r;
})();
function fftPotencia(frame, out) {
  const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) re[BITREV[i]] = frame[i];
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1, ang = (-2 * Math.PI) / size;
    for (let j = 0; j < half; j++) {
      const wr = Math.cos(ang * j), wi = Math.sin(ang * j);
      for (let s = j; s < N_FFT; s += size) {
        const t = s + half, tr = wr * re[t] - wi * im[t], ti = wr * im[t] + wi * re[t];
        re[t] = re[s] - tr; im[t] = im[s] - ti; re[s] += tr; im[s] += ti;
      }
    }
  }
  for (let k = 0; k < NB; k++) out[k] = re[k] * re[k] + im[k] * im[k];
}

const media = a => { let s = 0; for (const v of a) s += v; return s / a.length; };
const desvio = a => { const m = media(a); let s = 0; for (const v of a) s += (v - m) ** 2; return Math.sqrt(s / a.length); };
function percentil(a, q) {
  const s = Float64Array.from(a).sort(), pos = ((s.length - 1) * q) / 100, lo = Math.floor(pos), fr = pos - lo;
  return lo + 1 < s.length ? s[lo] + (s[lo + 1] - s[lo]) * fr : s[lo];
}

export function calidad(x) {
  let s = 0, clip = 0;
  for (const v of x) { s += v * v; if (Math.abs(v) >= 0.999) clip++; }
  return {
    duracion_s: x.length / SR,
    nivel_dbfs: 20 * Math.log10(Math.sqrt(s / x.length) + EPS),
    recorte_pct: (clip / x.length) * 100,
  };
}

export function extraer(entrada) {
  const n = Math.min(entrada.length, SR * MAX_SEG);
  if (n < N_FFT * 4) throw new Error('audio demasiado corto');
  const x = new Float64Array(n);
  let m = 0; for (let i = 0; i < n; i++) m += entrada[i]; m /= n;
  let ss = 0; for (let i = 0; i < n; i++) { x[i] = entrada[i] - m; ss += x[i] * x[i]; }
  const g = Math.sqrt(ss / n) + EPS; for (let i = 0; i < n; i++) x[i] /= g;

  const nF = 1 + Math.floor((n - N_FFT) / HOP);
  const P = Array.from({ length: nF }, () => new Float64Array(NB));
  const rms = new Float64Array(nF), buf = new Float64Array(N_FFT);
  for (let t = 0; t < nF; t++) {
    let e = 0;
    for (let i = 0; i < N_FFT; i++) { const v = x[t * HOP + i]; e += v * v; buf[i] = v * HANN[i]; }
    rms[t] = Math.sqrt(e / N_FFT);
    fftPotencia(buf, P[t]);
  }

  const Pm = new Float64Array(NB);
  for (const fr of P) for (let k = 0; k < NB; k++) Pm[k] += fr[k];
  for (let k = 0; k < NB; k++) Pm[k] /= nF;
  let total = EPS; for (const v of Pm) total += v;
  const E = (lo, hi) => { let s = 0; for (let k = 0; k < NB; k++) if (FREQS[k] >= lo && FREQS[k] < hi) s += Pm[k]; return s; };

  const f = {};
  for (const [lo, hi] of BANDAS) f[`banda_${lo}_${hi}`] = Math.log10(E(lo, hi) / total + EPS);
  f.ratio_rugido_normal = Math.log10((E(180, 285) + EPS) / (E(285, 500) + EPS));
  f.ratio_viento = Math.log10((E(0, 120) + EPS) / (E(180, 500) + EPS));
  f.ratio_alta_baja = Math.log10((E(1000, 8000) + EPS) / (E(0, 1000) + EPS));

  const cen = new Float64Array(nF), bw = new Float64Array(nF), ro = new Float64Array(nF), fl = new Float64Array(nF);
  for (let t = 0; t < nF; t++) {
    const fr = P[t];
    let pt = 0, pf = 0, lg = 0;
    for (let k = 0; k < NB; k++) { pt += fr[k]; pf += fr[k] * FREQS[k]; lg += Math.log(fr[k] + EPS); }
    const c = pf / (pt + EPS); cen[t] = c;
    let v = 0; for (let k = 0; k < NB; k++) v += fr[k] * (FREQS[k] - c) ** 2;
    bw[t] = Math.sqrt(v / (pt + EPS));
    let acc = 0, k85 = 0; const lim = 0.85 * pt;
    for (let k = 0; k < NB; k++) { acc += fr[k]; if (acc >= lim) { k85 = k; break; } }
    ro[t] = FREQS[k85];
    fl[t] = Math.exp(lg / NB) / (pt / NB + EPS);
  }
  f.centroide_media = media(cen); f.centroide_desvio = desvio(cen);
  f.ancho_banda = media(bw); f.rolloff85 = media(ro); f.planitud = media(fl);
  f.rms_cv = desvio(rms) / (media(rms) + EPS);
  f.rms_p95_p50 = percentil(rms, 95) / (percentil(rms, 50) + EPS);

  const mfcc = Array.from({ length: N_MFCC }, () => new Float64Array(nF));
  const logmel = new Float64Array(N_MELS);
  for (let t = 0; t < nF; t++) {
    for (let mm = 0; mm < N_MELS; mm++) { let s = 0; const w = W_MEL[mm], fr = P[t]; for (let k = 0; k < NB; k++) s += w[k] * fr[k]; logmel[mm] = Math.log(s + EPS); }
    for (let k = 1; k <= N_MFCC; k++) { let s = 0; const d = DCT[k]; for (let i = 0; i < N_MELS; i++) s += d[i] * logmel[i]; mfcc[k - 1][t] = s; }
  }
  for (let k = 0; k < N_MFCC; k++) f[`mfcc${k + 1}_media`] = media(mfcc[k]);
  for (let k = 0; k < N_MFCC; k++) f[`mfcc${k + 1}_desvio`] = desvio(mfcc[k]);

  const env = new Float64Array(nF);
  for (let t = 0; t < nF; t++) { let s = 0; for (let k = 0; k < NB; k++) if (FREQS[k] >= 180 && FREQS[k] < 500) s += P[t][k]; env[t] = Math.log(s + EPS); }
  const me = media(env); for (let t = 0; t < nF; t++) env[t] -= me;
  const nM = Math.floor(nF / 2) + 1, M = new Float64Array(nM), fm = new Float64Array(nM);
  for (let j = 0; j < nM; j++) {
    let re = 0, im = 0; const w = (-2 * Math.PI * j) / nF;
    for (let t = 0; t < nF; t++) { re += env[t] * Math.cos(w * t); im += env[t] * Math.sin(w * t); }
    M[j] = re * re + im * im; fm[j] = (j * (SR / HOP)) / nF;
  }
  let mTot = EPS; for (let j = 0; j < nM; j++) if (fm[j] >= 0.25 && fm[j] <= 15) mTot += M[j];
  for (const [lo, hi] of MOD_BANDAS) {
    let s = 0;
    for (let j = 0; j < nM; j++) if (fm[j] >= lo && (hi < 15 ? fm[j] < hi : fm[j] <= hi)) s += M[j];
    f[`mod_${fmtNum(lo)}_${fmtNum(hi)}`] = Math.log10(s / mTot + EPS);
  }
  return Object.fromEntries(NOMBRES.map(k => [k, f[k]]));
}

// Espectrograma para mostrar en pantalla (no entra al modelo): potencia en dB de 0 a fMax Hz,
// una columna por cuadro de 1024 muestras con salto de 512 (32 ms).
export function espectrograma(x, fMax = 2000) {
  const kMax = Math.min(NB - 1, Math.round((fMax * N_FFT) / SR));
  const frame = new Float64Array(N_FFT), pot = new Float64Array(NB), cols = [];
  const n = Math.min(x.length, MAX_SEG * SR);
  for (let s = 0; s + N_FFT <= n; s += HOP) {
    for (let i = 0; i < N_FFT; i++) frame[i] = x[s + i] * HANN[i];
    fftPotencia(frame, pot);
    cols.push(Float32Array.from({ length: kMax + 1 }, (_, k) => 10 * Math.log10(pot[k] + EPS)));
  }
  return { cols, fMax: (kMax * SR) / N_FFT, dt: HOP / SR };
}
