// Evaluador de modelos exportados por el proyecto.
// tipo "arboles" (por defecto, src/exportar_modelo.py): XGBoost aplanado; devuelve P(sin reina).
//   { nombre, features_version, feature_names[], base_margin, arboles: [{f,t,si,no,falta,hoja}], umbral, stats, metricas, entrenado_con, notas }
//   Opcional: lineal: {media[], escala[], coef[]} (regresión logística, src/exportar_modelo.py: exportar_lineal);
//   suma Σ coef·(x − media)/escala al margen. La Versión 4 es solo lineal (arboles: []).
// tipo "perfil" (src/perfil_virch.py): perfil de colmenas con reina del valle; devuelve el percentil de rareza.
//   { tipo: "perfil", feature_names[], perfil: {mediana[], escala[], recorte}, referencia[] (ordenada), umbral, stats, metricas, ... }

export async function cargarModelo(url) {
  const r = await fetch(url);
  if (!r.ok) return null;
  return r.json();
}

export const esPerfil = m => m?.tipo === 'perfil';

// Distancia al perfil: raíz del promedio de z² (z robusto, recortado).
export function distanciaPerfil(modelo, feats) {
  const { mediana, escala, recorte } = modelo.perfil;
  let s = 0;
  modelo.feature_names.forEach((n, i) => {
    const z = Math.max(-recorte, Math.min(recorte, (feats[n] - mediana[i]) / escala[i]));
    s += z * z;
  });
  return Math.sqrt(s / modelo.feature_names.length);
}

// Modelo de árboles: probabilidad de SIN reina. Modelo de perfil: fracción de colmenas con reina
// del valle que suenan más parecidas al perfil que esta toma (0 = muy típica, 1 = la más rara).
export function predecir(modelo, feats) {
  if (esPerfil(modelo)) {
    const d = distanciaPerfil(modelo, feats), ref = modelo.referencia;
    let k = 0;
    while (k < ref.length && ref[k] <= d) k++;
    return k / ref.length;
  }
  const x = modelo.feature_names.map(n => Math.fround(feats[n]));
  let margen = modelo.base_margin;
  if (modelo.lineal) {
    const { media, escala, coef } = modelo.lineal;
    modelo.feature_names.forEach((n, i) => { margen += coef[i] * (feats[n] - media[i]) / escala[i]; });
  }
  for (const a of modelo.arboles) {
    let i = 0;
    while (a.f[i] >= 0) {
      const v = x[a.f[i]];
      // XGBoost compara en float32: el umbral también se redondea a float32
      i = Number.isNaN(v) ? a.falta[i] : v < Math.fround(a.t[i]) ? a.si[i] : a.no[i];
    }
    margen += a.hoja[i];
  }
  return 1 / (1 + Math.exp(-margen));
}

// % de features a más de 3 desvíos del promedio de entrenamiento.
export function fueraDeDominio(modelo, feats) {
  const { media, desvio } = modelo.stats;
  let fuera = 0;
  modelo.feature_names.forEach((n, i) => {
    if (Math.abs((feats[n] - media[i]) / (desvio[i] || 1)) > 3) fuera++;
  });
  return (fuera / modelo.feature_names.length) * 100;
}
