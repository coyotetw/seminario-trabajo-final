// Grabación sin procesar a 16 kHz, lectura de archivos y codificación WAV.
import { SR } from './features.js';

// Sin cancelación de eco, sin supresión de ruido, sin control de ganancia:
// esos filtros están pensados para la voz y borran los graves del zumbido.
const RESTRICCIONES = {
  audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
};

export async function grabar(segundos, alAvanzar) {
  const stream = await navigator.mediaDevices.getUserMedia(RESTRICCIONES);
  const ctx = new AudioContext({ sampleRate: SR });
  await ctx.audioWorklet.addModule('js/grabador-worklet.js');
  const fuente = ctx.createMediaStreamSource(stream);
  const nodo = new AudioWorkletNode(ctx, 'grabador');
  const total = Math.round(segundos * ctx.sampleRate);
  const datos = new Float32Array(total);
  let n = 0;
  const ajustes = stream.getAudioTracks()[0].getSettings();
  return new Promise(resolve => {
    nodo.port.onmessage = e => {
      const bloque = e.data;
      const c = Math.min(bloque.length, total - n);
      datos.set(bloque.subarray(0, c), n);
      n += c;
      alAvanzar?.(n / total, bloque);
      if (n >= total) {
        fuente.disconnect(); nodo.disconnect();
        stream.getTracks().forEach(t => t.stop());
        ctx.close();
        resolve({ x: datos, srReal: ctx.sampleRate, ajustes });
      }
    };
    fuente.connect(nodo);
  });
}

// Frecuencia y canales reales leídos del encabezado WAV (decodeAudioData los oculta al re-muestrear).
function cabeceraWav(buf) {
  const v = new DataView(buf);
  if (buf.byteLength < 44 || v.getUint32(0, false) !== 0x52494646) return null; // 'RIFF'
  return { sr: v.getUint32(24, true), canales: v.getUint16(22, true) };
}

// Decodifica un archivo de audio y lo pasa a mono 16 kHz (promedio de canales, como en Python).
export async function leerArchivo(file) {
  const buf = await file.arrayBuffer();
  const cab = cabeceraWav(buf);
  const off = new OfflineAudioContext(1, 1, SR);           // decodifica directo a 16 kHz
  const dec = await off.decodeAudioData(buf);
  // hasta 3 minutos: la limpieza saca la voz del principio y necesita margen (las medidas usan como máximo 60 s)
  const n = Math.min(dec.length, SR * 180);
  const x = new Float32Array(n);
  for (let c = 0; c < dec.numberOfChannels; c++) {
    const ch = dec.getChannelData(c);
    for (let i = 0; i < n; i++) x[i] += ch[i] / dec.numberOfChannels;
  }
  return { x, srOriginal: cab?.sr ?? null, canales: cab?.canales ?? dec.numberOfChannels };
}

export function aWav(x, sr = SR) {
  const buf = new ArrayBuffer(44 + x.length * 2), v = new DataView(buf);
  const txt = (o, s) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  txt(0, 'RIFF'); v.setUint32(4, 36 + x.length * 2, true); txt(8, 'WAVE'); txt(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  txt(36, 'data'); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 0x7fff, true);
  return new Uint8Array(buf);
}
