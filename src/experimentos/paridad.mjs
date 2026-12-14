// Corre el motor JS de la app sobre audios .f32 (mono, 16 kHz) y, opcionalmente, un modelo exportado.
// Uso: node paridad.mjs <carpeta_f32> [modelo.json]  -> imprime JSON {archivo: {features, p_sin_reina}}
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { extraer } from '../../app/www/js/features.js';
import { predecir } from '../../app/www/js/modelo.js';

const [dir, rutaModelo] = process.argv.slice(2);
const modelo = rutaModelo ? JSON.parse(readFileSync(rutaModelo, 'utf8')) : null;
const out = {};
for (const f of readdirSync(dir).filter(n => n.endsWith('.f32')).sort()) {
  const b = readFileSync(join(dir, f));
  const x = new Float32Array(b.buffer, b.byteOffset, b.length / 4);
  const t0 = performance.now();
  const feats = extraer(x);
  out[f] = { features: feats, ms: performance.now() - t0, p_sin_reina: modelo ? predecir(modelo, feats) : null };
}
console.log(JSON.stringify(out));
