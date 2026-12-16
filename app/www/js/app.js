import { extraer, calidad, espectrograma, NOMBRES, VERSION } from './features.js';
import { cargarModelo, predecir, fueraDeDominio, esPerfil } from './modelo.js';
import { grabar, leerArchivo, aWav } from './audio.js';
import { limpiar } from './limpieza.js';

const $ = s => document.querySelector(s);
const pct = v => `${Math.round(v * 100)} %`;
const num = (v, d = 1) => Number(v).toLocaleString('es-AR', { maximumFractionDigits: d, minimumFractionDigits: d });
const Cap = window.Capacitor;
const Plug = Cap?.Plugins ?? {};
const DURACION = 60;
const ANILLO = 339.3;   // 2·π·54, perímetro del anillo de avance

// Umbrales de control de calidad (iguales a src/importar_tomas.py)
const QC = { vientoMax: -0.3, nivelMin: -50, recorteMax: 2, duracionMin: 30 };

const ESTADOS = {
  no_inspeccionada: 'No inspeccionada', con_reina: 'Con reina', reina_debil: 'Reina débil', dos_reinas: 'Dos reinas',
  cambio_reina: 'Cambiando la reina', reina_rechazada: 'Reina rechazada', enjambrazon: 'Enjambró', reina_virgen: 'Reina virgen',
  sin_reina_reciente: 'Sin reina, reciente', sin_reina: 'Sin reina', celdas_reales: 'Sin reina, celdas reales', obreras_ponedoras: 'Obreras ponedoras',
};
// Para entrenar el modelo de con/sin reina: «con» y «sin» entran; los estados de cambio se guardan aparte
// (sirven para un modelo de varios estados cuando haya suficientes tomas).
const ETIQUETA = {
  no_inspeccionada: 'pendiente', con_reina: 'con', reina_debil: 'aparte', dos_reinas: 'aparte', cambio_reina: 'aparte',
  reina_rechazada: 'aparte', enjambrazon: 'aparte', reina_virgen: 'aparte',
  sin_reina_reciente: 'sin', sin_reina: 'sin', celdas_reales: 'sin', obreras_ponedoras: 'sin',
};
// Lo que dijo la app frente a lo que se vio
const COMPARACION = {
  acierto_sin_reina: 'Acierto: detectó la orfandad', acierto_con_reina: 'Acierto: con reina',
  falsa_alarma: 'Falsa alarma', no_detectada: 'No la detectó', no_concluyente: 'La app no se jugó',
  pendiente: 'Falta abrir la colmena', aparte: 'Estado de cambio (aparte)', sin_estimacion: 'La app no dio estimación',
};
function comparar(pred, estadoObs) {
  const et = ETIQUETA[estadoObs] ?? 'aparte';
  if (et === 'pendiente' || et === 'aparte') return et;
  if (!pred || pred.p == null) return 'sin_estimacion';
  if (pred.veredicto === 'no_concluyente') return 'no_concluyente';
  const alerta = pred.p >= pred.umbral;
  if (et === 'sin') return alerta ? 'acierto_sin_reina' : 'no_detectada';
  return alerta ? 'falsa_alarma' : 'acierto_con_reina';
}

const estado = { modo: 'referencia', modelos: {}, origenModelo: {}, ultima: null, microfono: null };

const TEXTOS = {
  referencia: {
    intro: `<p><b>Modo Referencia.</b> Usa el modelo entrenado con BeeAudio: 4 colmenas de California, 2022.</p>
      <p class="ayuda">Sirve para ver cómo responde un modelo de otra región. Si el audio no se parece a lo que el modelo vio al entrenar, la app lo avisa.</p>`,
  },
  virch: {
    intro: `<p><b>Escuchá tu colmena.</b> Grabá 60 segundos en la piquera y la app te da una estimación de si tiene reina.</p>
      <p class="ayuda">El modelo todavía está aprendiendo: por eso, después de grabar, contanos qué viste al abrir la colmena. Cada toma del valle lo hace más preciso.</p>`,
  },
};

// Meta del dataset del valle (ver docs/metodologia_tomas_virch.md): colmenas distintas por clase
const META_POR_CLASE = 20;
const SIN_REINA = ['sin_reina', 'sin_reina_reciente', 'celdas_reales', 'obreras_ponedoras'];

// ---------------------------------------------------------------- modelos
const metrica = (m, k) => m?.[k] ?? m?.[k.toUpperCase()] ?? m?.[k.replace(/_/g, ' ')];

function validarModelo(m) {
  const cuerpo = esPerfil(m) ? m.perfil && Array.isArray(m.referencia) : Array.isArray(m?.arboles);
  if (!m || !cuerpo || !Array.isArray(m.feature_names) || typeof m.umbral !== 'number') {
    return 'El archivo no es un modelo exportado por el proyecto.';
  }
  if (m.features_version !== VERSION) return `El modelo usa ${m.features_version}; la app calcula ${VERSION}.`;
  const faltan = m.feature_names.filter(n => !NOMBRES.includes(n));
  if (faltan.length) return `El modelo pide características que la app no calcula: ${faltan.slice(0, 3).join(', ')}…`;
  return null;
}

const modoDe = m => /virch/i.test(`${m.nombre} ${m.entrenado_con}`) ? 'virch' : 'referencia';

async function cargarModelos() {
  for (const modo of ['referencia', 'virch']) {
    const guardado = localStorage.getItem(`modelo_${modo}`);
    let m = null, origen = null;
    if (guardado) {
      try { m = JSON.parse(guardado); origen = 'instalado'; } catch { localStorage.removeItem(`modelo_${modo}`); }
    }
    if (!m) {
      m = await cargarModelo(`modelos/modelo_${modo}.json`).catch(() => null);
      origen = m ? 'incluido en la app' : null;
    }
    if (m && validarModelo(m)) { m = null; origen = null; }
    estado.modelos[modo] = m; estado.origenModelo[modo] = origen;
  }
}

function pintarModelos() {
  const filas = ['referencia', 'virch'].map(modo => {
    const m = estado.modelos[modo];
    const titulo = modo === 'referencia' ? 'Referencia (California)' : 'VIRCh (valle)';
    if (!m) return `<div class="modelo"><b>${titulo}</b><p class="meta">Sin modelo instalado.</p></div>`;
    const g = m.metricas?.por_grabacion, c = m.metricas?.colmena_no_vista;
    if (esPerfil(m)) {
      const mt = m.metricas ?? {};
      return `<div class="modelo"><b>${titulo} · en construcción</b>
        <p class="meta">${m.entrenado_con ?? ''} · ${estado.origenModelo[modo]}</p>
        <p class="meta">Perfil de ${mt.colmenas_con_reina} colmenas con reina. Probado con ${mt.colmenas_sin_reina} sin reina${(mt.sin_reina ?? []).map(s => `: sonó más distinta que el ${pct(s.percentil)} de las con reina`).join('')}.</p>
        ${estado.origenModelo[modo] === 'instalado' ? `<button data-quitar="${modo}">Quitar este modelo</button>` : ''}</div>`;
    }
    return `<div class="modelo"><b>${titulo}</b>
      <p class="meta">${m.entrenado_con ?? ''} · ${estado.origenModelo[modo]}</p>
      ${g ? `<p class="meta">Por grabación: AUROC ${num(metrica(g, 'auroc'), 2)}</p>` : ''}
      ${c ? `<p class="meta">Colmena no vista: AUROC ${num(metrica(c, 'auroc'), 2)} (0,5 = azar)</p>` : ''}
      ${estado.origenModelo[modo] === 'instalado' ? `<button data-quitar="${modo}">Quitar este modelo</button>` : ''}</div>`;
  });
  $('#lista-modelos').innerHTML = filas.join('');
  document.querySelectorAll('[data-quitar]').forEach(b => b.addEventListener('click', async () => {
    localStorage.removeItem(`modelo_${b.dataset.quitar}`);
    await cargarModelos(); pintarModelos(); cambiarModo(estado.modo);
  }));
}

$('#archivo-modelo').addEventListener('change', async e => {
  const file = e.target.files[0]; if (!file) return;
  const msg = $('#msg-modelo'); msg.className = '';
  try {
    const m = JSON.parse(await file.text());
    const error = validarModelo(m);
    if (error) throw new Error(error);
    const modo = modoDe(m);
    localStorage.setItem(`modelo_${modo}`, JSON.stringify(m));
    await cargarModelos(); pintarModelos(); cambiarModo(modo);
    msg.textContent = `Modelo instalado en el modo ${modo === 'virch' ? 'VIRCh' : 'Referencia'}: ${m.nombre}.`;
  } catch (err) {
    msg.className = 'error';
    msg.textContent = err.name === 'QuotaExceededError' ? 'El modelo es demasiado grande para guardarlo en el teléfono.' : `No se pudo instalar: ${err.message}`;
  }
  e.target.value = '';
});

// ---------------------------------------------------------------- modos
function cambiarModo(modo) {
  estado.modo = modo;
  document.querySelectorAll('.tab').forEach(b => {
    b.classList.toggle('activo', b.dataset.modo === modo);
    b.setAttribute('aria-selected', b.dataset.modo === modo);
  });
  const m = estado.modelos[modo];
  $('#intro').innerHTML = TEXTOS[modo].intro + (m ? '' : modo === 'referencia'
    ? '<p class="aviso">Todavía no hay modelo de referencia. Instalá <code>modelo_referencia.json</code> en <b>Modelos</b>, al final de la pantalla.</p>'
    : estado.modelos.referencia ? '' : '<p class="aviso">Todavía no hay modelo instalado: la app graba y guarda las tomas para entrenarlo.</p>');
  const chip = $('#estado-modelo');
  const experimental = modo === 'virch' && !m && estado.modelos.referencia;
  chip.textContent = esPerfil(m) ? 'Modelo del valle · en construcción' : m ? `Modelo listo · ${m.nombre}` : experimental ? 'Estimación experimental · modelo en construcción' : 'Sin modelo · solo grabación';
  chip.classList.toggle('listo', !!m || !!experimental);
  $('#etiquetado').hidden = !(modo === 'virch' && estado.ultima);
  if (estado.ultima) mostrarResultado();
}

// ---------------------------------------------------------------- análisis
function analizar(x, origen) {
  const q = calidad(x);
  const f = extraer(x);
  const li = limpiar(x, { minimos: false });   // solo se corta donde hay voz o golpes                       // como el conjunto de entrenamiento de la Versión 4
  const fl = li.x ? extraer(li.x) : null;
  estado.ultima = { x, q, f, li, fl, origen, fecha: new Date().toISOString() };
  mostrarResultado();
  if (estado.modo === 'virch') {
    $('#etiquetado').hidden = false; $('#guardado').textContent = '';
    $('#momento-toma').textContent = `Toma del ${new Date(estado.ultima.fecha).toLocaleString('es-AR', { dateStyle: 'full', timeStyle: 'short' })} · índice de viento medido ${num(f.ratio_viento, 2)} (bien si es menor que ${num(QC.vientoMax, 1)})`;
  }
  $('#resultado').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function controles(q, f) {
  return [
    { ok: q.duracion_s >= QC.duracionMin, si: `Duración: ${num(q.duracion_s, 0)} s`, no: `Dura ${num(q.duracion_s, 0)} s: hacen falta al menos ${QC.duracionMin}.` },
    { ok: f.ratio_viento <= QC.vientoMax, si: 'Viento bajo', no: 'Mucho viento: la energía por debajo de 120 Hz tapa el zumbido. Repetí con la espuma o reparando el teléfono.' },
    { ok: q.nivel_dbfs >= QC.nivelMin, si: `Nivel suficiente (${num(q.nivel_dbfs, 0)} dBFS)`, no: 'Nivel muy bajo: acercá el teléfono a la piquera.' },
    { ok: q.recorte_pct <= QC.recorteMax, si: 'Sin saturación', no: 'El audio satura: alejá un poco el teléfono o sacalo del contacto con la madera.' },
  ];
}
const problemasCalidad = (q, f) => controles(q, f).filter(c => !c.ok).map(c => c.no);

function escala(p, umbral, bajo) {
  return `<div class="escala" role="img" aria-label="Puntaje ${pct(p)}; alerta desde ${pct(umbral)}">
      ${bajo != null ? `<span class="marca-u" style="left:${bajo * 100}%; border-left-color:#2F6690"></span>` : ''}
      <span class="marca-u" style="left:${umbral * 100}%"></span>
      <span class="marca-p" style="left:${p * 100}%"></span></div>
    <div class="escala-pie"><span>0 %</span><span>alerta desde ${pct(umbral)}</span><span>100 %</span></div>`;
}

const veredicto = (cls, icono, titulo, texto) =>
  `<div class="veredicto ${cls}"><span class="icono" aria-hidden="true">${icono}</span><div><strong>${titulo}</strong><p>${texto}</p></div></div>`;

function mostrarResultado() {
  const { q, f, li, fl, origen } = estado.ultima;
  const m = estado.modelos[estado.modo];
  const ctrl = controles(q, f);
  const qcOk = ctrl.every(c => c.ok);
  estado.ultima.pred = null;
  let html = `<h2><span class="paso"><b>2</b></span> Resultado</h2><p class="ayuda">${origen}</p>`;

  if (estado.modo === 'referencia') {
    if (!m) html += veredicto('v-neutro', '?', 'Sin modelo de referencia', 'La toma se analizó, pero falta instalar el modelo para estimar la probabilidad.');
    else {
      const p = predecir(m, f), ood = fueraDeDominio(m, f), alerta = p >= m.umbral;
      html += `<div class="medida"><span class="cifra">${pct(p)}<small>probabilidad de sin reina</small></span>${escala(p, m.umbral)}</div>`;
      html += alerta
        ? veredicto('v-alerta', '!', 'El modelo marcaría alerta', 'Según el modelo de California, esta colmena se parece a las que estaban sin reina.')
        : veredicto('v-ok', '✓', 'El modelo no marcaría alerta', 'Según el modelo de California, esta colmena se parece a las que tenían reina.');
      if (ood > 20) html += `<div class="aviso grave"><b>Resultado no confiable.</b> El ${num(ood, 0)} % de las características está fuera de lo que el modelo vio al entrenar. El audio es de otro micrófono, otra región u otras condiciones.</div>`;
      else if (ood > 5) html += `<div class="aviso">Cautela: el ${num(ood, 0)} % de las características está fuera de rango.</div>`;
    }
  } else if (!qcOk) {
    html += veredicto('v-neutro', '↻', 'Repetir la toma', 'La grabación no pasó el control de calidad. Mirá el detalle abajo.');
  } else if (!m) {
    const ref = estado.modelos.referencia;
    if (!ref) {
      html += veredicto('v-neutro', '✓', 'Toma válida', 'Todavía no hay modelo instalado: guardala abajo con lo que viste al abrir la colmena.');
    } else {
      // Estimación experimental con el modelo de referencia, mientras no exista el modelo del valle
      const p = predecir(ref, f), ood = fueraDeDominio(ref, f), alta = p >= ref.umbral;
      html += `<p class="sello">Estimación experimental · certeza baja</p>`;
      html += `<div class="medida"><span class="cifra">${pct(p)}<small>señal de orfandad</small></span>${escala(p, ref.umbral)}</div>`;
      if (ood > 20) {
        // El sonido está lejos de lo que el modelo conoce: se muestra como pista, sin colores de alarma
        html += veredicto('v-neutro', '?', `Pista débil: tiende a “${alta ? 'sin reina' : 'con reina'}”`,
          'Tu colmena suena distinta a las que conoce el modelo, así que esta pista vale poco. Lo que sí vale mucho es tu toma: contanos abajo qué viste al abrirla.');
        html += `<div class="aviso">El ${num(ood, 0)} % de las medidas de este sonido está fuera de lo que el modelo escuchó al entrenar. Con tomas del valle como esta, el modelo va a aprender a escuchar las colmenas de acá.</div>`;
      } else {
        html += alta
          ? veredicto('v-alerta', '!', 'Suena parecido a una colmena sin reina', 'Si podés, abrila y buscá huevos frescos y celdas reales. Contanos abajo qué encontraste.')
          : veredicto('v-ok', '✓', 'Suena parecido a una colmena con reina', 'Igual vale la pena confirmarlo en la próxima revisión. Contanos abajo qué encontraste.');
      }
      html += `<details><summary>¿Qué tan confiable es esta estimación?</summary>
        <p>Por ahora, poco. El modelo aprendió con 4 colmenas de California, y con colmenas que no conoce acierta casi como tirar una moneda.
        Para que sea confiable en el valle hacen falta tomas de unas ${META_POR_CLASE} colmenas con reina y ${META_POR_CLASE} sin reina, cada una con lo que se vio al abrirla.
        Por eso no la uses para decidir el manejo: usala como una pista y ayudanos a mejorarla.</p></details>`;
    }
  } else if (esPerfil(m)) {
    // Modelo del valle provisorio: cuánto se aparta del sonido de las colmenas con reina del VIRCh
    const p = predecir(m, f), ood = fueraDeDominio(m, f), mt = m.metricas ?? {};
    html += `<p class="sello">Modelo del valle · en construcción</p>`;
    html += `<div class="medida"><span class="cifra">${pct(p)}<small>qué tan distinta suena</small></span>${escala(p, m.umbral)}</div>`;
    html += p >= m.umbral
      ? veredicto('v-alerta', '!', 'Suena distinta a las colmenas con reina del valle',
        `Suena más rara que el ${pct(p)} de las ${mt.colmenas_con_reina} colmenas con reina que conocemos. Puede ser la reina, pero también viento, golpes o el micrófono: si podés, abrila y contanos qué viste.`)
      : p >= 0.6
        ? veredicto('v-neutro', '~', 'Algo distinta, dentro de lo común',
          'Hay colmenas con reina del valle que suenan así. Igual vale la pena confirmarlo en la próxima revisión.')
        : veredicto('v-ok', '✓', 'Suena como las colmenas con reina del valle',
          'Se parece a la mayoría de las colmenas con reina que grabamos. Contanos abajo qué viste al abrirla.');
    if (ood > 20) html += `<div class="aviso">El ${num(ood, 0)} % de las medidas está fuera de lo que se grabó hasta ahora en el valle: puede ser otra época del año, otro apiario u otro teléfono.</div>`;
    const ref = estado.modelos.referencia;
    html += `<details><summary>¿Qué tan confiable es?</summary>
      <p>Todavía poco. Este modelo conoce ${mt.colmenas_con_reina} colmenas con reina de ${m.entrenado_con?.match(/(\d+) apiarios/)?.[1] ?? 'pocos'} apiarios y solo ${mt.colmenas_sin_reina} sin reina.
      No sabe reconocer la orfandad: avisa cuando una colmena suena distinta a lo normal. Además, cada apiario suena diferente (época, lugar, teléfono), así que un apiario nuevo puede parecer “raro” sin estar huérfano.</p>
      <p>Para que aprenda a distinguir con y sin reina hacen falta unas ${META_POR_CLASE} colmenas sin reina, cada una con lo que se vio al abrirla.</p>
      ${ref ? `<p class="meta">Para comparar, el modelo de California le da a esta toma ${pct(predecir(ref, f))} de señal de orfandad (con colmenas que no conoce acierta casi como tirar una moneda).</p>` : ''}
    </details>`;
  } else {
    const bajo = m.umbral_bajo ?? m.umbral / 2, c = m.metricas?.colmena_no_vista ?? {};
    html += `<p class="sello">${m.nombre}</p>`;
    if (!fl) {
      estado.ultima.pred = { modelo: m.nombre, p: null, veredicto: 'repetir' };
      html += veredicto('v-neutro', '↻', 'Repetir la toma',
        `Quedan solo ${li.limpio} segundos sin voz ni golpes. Grabá un minuto entero sin hablar y sin tocar la colmena.`);
    } else {
    const p = predecir(m, fl), ood = fueraDeDominio(m, fl);
    estado.ultima.pred = { modelo: m.nombre, p, umbral: m.umbral, umbral_bajo: bajo, fuera_de_rango_pct: ood,
      veredicto: ood > 20 ? 'no_concluyente' : p >= m.umbral ? 'probable_huerfana' : p <= bajo ? 'probable_con_reina' : 'no_concluyente',
      segundos_analizados: `${li.inicio}-${li.fin}`, segundos_con_voz: li.medio.join(' ') };
    html += `<p class="ayuda">${li.inicio === 0 && li.fin >= Math.floor(li.duracion) ? `Se analizó la grabación completa (${num(li.duracion, 0)} s): no se detectó voz ni golpes.` : `Se analizaron los segundos ${li.inicio} a ${li.fin} de ${num(li.duracion, 0)}: se sacaron las partes con voz, golpes o ruidos.`}${li.medio.length ? ` Puede haber voz en el segundo ${li.medio.join(', ')}.` : ''}</p>`;
    html += `<div class="medida"><span class="cifra">${pct(p)}<small>puntaje de orfandad</small></span>${escala(p, m.umbral, bajo)}</div>`;
    html += ood > 20 ? veredicto('v-neutro', '?', 'No concluyente', 'El audio no se parece a las tomas de entrenamiento. Repetí siguiendo el protocolo.')
      : p >= m.umbral ? veredicto('v-alerta', '!', 'Probable huérfana', 'Revisá esta colmena primero: buscá huevos y celdas reales.')
        : p <= bajo ? veredicto('v-ok', '✓', 'Probable con reina', 'No hace falta priorizarla. La inspección regular sigue valiendo.')
          : veredicto('v-neutro', '?', 'No concluyente', 'Repetí la toma en otro momento del día o inspeccioná.');
    if (c.auroc) html += `<details><summary>¿Qué tan confiable es?</summary>
      <p>Se entrenó con ${m.entrenado_con}. Probado con colmenas que no conocía, separa con y sin reina con un AUROC de ${num(c.auroc, 2)} (0,5 = azar)
      y avisó en ${c.sin_reina_detectadas} de ${c.n_sin_reina} colmenas sin reina, con ${c.falsas_alarmas} falsas alarmas en ${c.n_con_reina} con reina.</p>
      <p>Todavía son pocas colmenas sin reina: usalo para decidir qué colmena revisar primero, no para reemplazar la revisión. Contanos abajo qué viste al abrirla.</p></details>`;
    }
  }

  html += `<h3>Espectrograma</h3>
    <figure class="espectro"><canvas id="espectro" width="720" height="300" role="img"
      aria-label="Espectrograma de la toma: tiempo en el eje horizontal, frecuencia de 0 a 2000 Hz en el vertical"></canvas>
      <figcaption>Tiempo →, de 0 a 2.000 Hz hacia arriba. Más claro = más energía. El zumbido de la colmena es la franja de 200 a 500 Hz; el “canto” de las reinas vírgenes (piping) se ve como líneas finas y cortas entre 300 y 500 Hz.</figcaption></figure>`;
  html += `<h3>Control de calidad</h3><ul class="calidad">${ctrl.map(c =>
    `<li><span class="${c.ok ? 'si' : 'no'}">${c.ok ? '✓ Bien' : '✗ Falla'}</span><span>${c.ok ? c.si : c.no}</span></li>`).join('')}</ul>`;
  html += `<details><summary>Ver características medidas</summary><table>
    <tr><td>Nivel</td><td>${num(q.nivel_dbfs, 1)} dBFS</td></tr>
    <tr><td>Saturación</td><td>${num(q.recorte_pct, 2)} %</td></tr>
    <tr><td>Índice de viento (log, debe ser &lt; ${num(QC.vientoMax, 1)})</td><td>${num(f.ratio_viento, 2)}</td></tr>
    <tr><td>Rugido 180–285 / 285–500 Hz (log)</td><td>${num(f.ratio_rugido_normal, 2)}</td></tr>
    <tr><td>Centroide espectral</td><td>${num(f.centroide_media, 0)} Hz</td></tr>
    <tr><td>Modulación 2–6 Hz (log)</td><td>${num(f['mod_2.0_6.0'], 2)}</td></tr>
    </table></details>`;
  const r = $('#resultado'); r.innerHTML = html; r.hidden = false;
  dibujarEspectro($('#espectro'), estado.ultima);
}

// Colores de oscuro a ámbar claro (mismos tonos de la app)
const PALETA = [[31, 26, 20], [74, 45, 36], [140, 70, 30], [214, 140, 40], [246, 214, 140], [255, 250, 235]];
function color(t) {
  const u = Math.max(0, Math.min(1, t)) * (PALETA.length - 1), i = Math.min(PALETA.length - 2, Math.floor(u)), f = u - i;
  return PALETA[i].map((c, k) => Math.round(c + (PALETA[i + 1][k] - c) * f));
}

function dibujarEspectro(cv, ultima) {
  if (!cv) return;
  ultima.espectro ??= espectrograma(ultima.x);
  const { cols } = ultima.espectro;
  if (!cols.length) return;
  const W = cv.width, H = cv.height, nb = cols[0].length;
  // rango de color: del percentil 5 al 99,5 de toda la toma
  const todos = Float32Array.from(cols.flatMap(c => Array.from(c))).sort();
  const lo = todos[Math.floor(todos.length * 0.05)], hi = todos[Math.floor(todos.length * 0.995)];
  const ctx = cv.getContext('2d'), img = ctx.createImageData(W, H);
  for (let xpx = 0; xpx < W; xpx++) {
    const c = cols[Math.min(cols.length - 1, Math.floor((xpx * cols.length) / W))];
    for (let ypx = 0; ypx < H; ypx++) {
      const k = Math.min(nb - 1, Math.floor(((H - 1 - ypx) * nb) / H));
      const [r, g, b] = color((c[k] - lo) / (hi - lo || 1));
      const o = (ypx * W + xpx) * 4;
      img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  // guías de frecuencia
  ctx.font = "bold 15px system-ui, sans-serif"; ctx.textBaseline = 'middle';
  for (const hz of [250, 500, 1000, 1500]) {
    const y = H - (hz / ultima.espectro.fMax) * H;
    ctx.strokeStyle = 'rgba(255,255,255,0.25)'; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,0.85)'; ctx.fillText(`${hz} Hz`, 6, y - 9);
  }
}

// ---------------------------------------------------------------- grabación y archivo
function avanceAnillo(a) { $('#anillo-avance').style.strokeDashoffset = ANILLO * (1 - a); }

$('#btn-grabar').addEventListener('click', async () => {
  const b = $('#btn-grabar'); b.disabled = true; b.classList.add('grabando');
  $('#progreso').hidden = false; avanceAnillo(0);
  try {
    const { x, srReal, ajustes } = await grabar(DURACION, (avance, bloque) => {
      avanceAnillo(avance);
      let s = 0; for (const v of bloque) s += v * v;
      const db = 20 * Math.log10(Math.sqrt(s / bloque.length) + 1e-10);
      $('#medidor-nivel').style.width = `${Math.max(0, Math.min(100, (db + 70) * 1.6))}%`;
      const faltan = Math.ceil(DURACION * (1 - avance));
      $('#grabar-texto').textContent = `${faltan} s`;
      $('#texto-progreso').textContent = 'Grabando · no hables cerca del teléfono';
    });
    estado.microfono = ajustes;
    $('#texto-progreso').textContent = srReal === 16000 ? 'Listo.' : `Atención: el teléfono grabó a ${srReal} Hz.`;
    analizar(x, `Grabación de ${num(x.length / 16000, 0)} s · ${new Date().toLocaleString('es-AR')}`);
  } catch (e) {
    $('#texto-progreso').textContent = `No se pudo grabar: ${e.message}. Revisá el permiso de micrófono.`;
  } finally {
    b.disabled = false; b.classList.remove('grabando'); $('#grabar-texto').textContent = 'Grabar';
  }
});

$('#archivo').addEventListener('change', async e => {
  const lista = [...e.target.files];
  if (lista.length > 1) { e.target.value = ''; return cargarLote(lista); }
  const file = lista[0]; if (!file) return;
  $('#progreso').hidden = false; $('#texto-progreso').textContent = 'Leyendo archivo…';
  try {
    const { x, srOriginal, canales } = await leerArchivo(file);
    $('#texto-progreso').textContent = '';
    estado.microfono = null;
    analizar(x, `${file.name} · ${srOriginal ? `original ${srOriginal} Hz, ` : ''}${canales} canal(es) → mono 16 kHz`);
  } catch (err) { $('#texto-progreso').textContent = `No se pudo leer el archivo: ${err.message}`; }
  e.target.value = '';
});

// ---------------------------------------------------------------- guardado de tomas
const CARPETA = 'tomas';
const indice = () => JSON.parse(localStorage.getItem('tomas') ?? '[]');

function actualizarConteo() {
  const t = indice().map(r => ({ ...r, etiqueta_entrenamiento: r.etiqueta_entrenamiento ?? ETIQUETA[r.estado],
    comparacion: r.comparacion ?? (ETIQUETA[r.estado] === 'pendiente' ? 'pendiente' : ETIQUETA[r.estado] === 'aparte' ? 'aparte' : 'sin_estimacion') }));
  $('#n-tomas').textContent = t.length;
  $('#n-etiquetadas').textContent = t.filter(r => r.estado !== 'no_inspeccionada').length;
  $('#n-colmenas').textContent = new Set(t.map(r => `${r.apiario}/${r.colmena}`)).size;
  // Avance hacia la meta del valle: colmenas distintas, con tomas válidas e inspeccionadas, según su último estado
  const ultimo = new Map();
  for (const r of t) if (r.qc_ok && !r.simulada && r.estado !== 'no_inspeccionada' && r.estado !== 'reina_virgen') ultimo.set(`${r.apiario}/${r.colmena}`, r.estado);
  const sin = [...ultimo.values()].filter(e => SIN_REINA.includes(e)).length;
  const con = [...ultimo.values()].filter(e => e === 'con_reina').length;
  for (const [id, n] of [['con', con], ['sin', sin]]) {
    $(`#meta-${id}`).textContent = `${n} de ${META_POR_CLASE}`;
    $(`#barra-${id}`).style.width = `${Math.min(100, 100 * n / META_POR_CLASE)}%`;
  }
  const pendientes = t.filter(r => !r.enviada).length;
  const b = $('#btn-enviar');
  b.disabled = pendientes === 0;
  b.textContent = pendientes ? `Enviar ${pendientes} ${pendientes === 1 ? 'toma nueva' : 'tomas nuevas'}` : 'No hay tomas nuevas para enviar';
  pintarRegistro(t);
}

const COLUMNAS = ['id', 'apiario', 'colmena', 'fecha_toma', 'hora', 'estado', 'etiqueta_entrenamiento', 'zanganos', 'viento',
  'indice_viento', 'temperatura', 'ubicacion', 'fecha_inspeccion', 'modelo_app', 'p_sin_reina_app', 'umbral_app', 'veredicto_app',
  'comparacion', 'segundos_con_voz', 'qc_ok', 'notas'];

function resumenRegistro(r) {
  const pr = r.prediccion_app ?? {};
  return { id: r.id, apiario: r.apiario, colmena: r.colmena, fecha_toma: r.fecha_toma, hora: r.hora, estado: r.estado,
    etiqueta_entrenamiento: r.etiqueta_entrenamiento, zanganos: r.zanganos, viento: r.viento, indice_viento: r.indice_viento,
    temperatura: r.temperatura, ubicacion: r.ubicacion, fecha_inspeccion: r.fecha_inspeccion, notas: r.notas,
    modelo_app: pr.modelo ?? '', p_sin_reina_app: pr.p ?? '', umbral_app: pr.umbral ?? '', veredicto_app: pr.veredicto ?? '',
    segundos_con_voz: pr.segundos_con_voz ?? '', comparacion: r.comparacion, qc_ok: r.qc_ok };
}

function pintarRegistro(t) {
  const n = k => t.filter(r => r.comparacion === k).length;
  $('#resumen-registro').innerHTML = [['acierto_sin_reina', 'detectó sin reina'], ['acierto_con_reina', 'aciertos con reina'],
    ['falsa_alarma', 'falsas alarmas'], ['no_detectada', 'no detectadas'], ['pendiente', 'falta abrir']]
    .map(([k, txt]) => `<div><b>${n(k)}</b><span>${txt}</span></div>`).join('');
  const opciones = Object.entries(ESTADOS).filter(([k]) => k !== 'no_inspeccionada')
    .map(([k, v]) => `<option value="${k}">${v}</option>`).join('');
  $('#ultimas').innerHTML = t.slice(-15).reverse().map(r => `<li>
      <span><b>${r.apiario} · ${r.colmena}</b>${r.qc_ok ? '' : ' (no pasó calidad)'}<br>
        ${new Date(r.fecha_toma).toLocaleString('es-AR', { dateStyle: 'short', timeStyle: 'short' })} · viento ${r.viento ?? 'SD'}<br>
        App: ${r.p_sin_reina_app === '' || r.p_sin_reina_app == null ? 'sin estimación' : pct(r.p_sin_reina_app)}</span>
      <span>${ESTADOS[r.estado] ?? r.estado}<br><em class="comp comp-${r.comparacion}">${COMPARACION[r.comparacion] ?? ''}</em>
        ${r.estado === 'no_inspeccionada' ? `<select data-completar="${r.id}" aria-label="Completar lo que se vio en ${r.colmena}"><option value="">Completar…</option>${opciones}</select>` : ''}</span>
    </li>`).join('');
}

// Completar después lo que se vio al abrir la colmena: actualiza la ficha guardada y vuelve a quedar para enviar
$('#ultimas').addEventListener('change', async e => {
  const id = e.target.dataset.completar, nuevo = e.target.value;
  if (!id || !nuevo) return;
  const t = indice(), r = t.find(x => x.id === id);
  const pred = r.p_sin_reina_app === '' ? null : { p: r.p_sin_reina_app, umbral: r.umbral_app, veredicto: r.veredicto_app };
  Object.assign(r, { estado: nuevo, etiqueta_entrenamiento: ETIQUETA[nuevo], comparacion: comparar(pred, nuevo),
    fecha_inspeccion: new Date().toISOString().slice(0, 10), enviada: false });
  localStorage.setItem('tomas', JSON.stringify(t));
  if (Plug.Filesystem) {
    try {
      const { data } = await Plug.Filesystem.readFile({ path: `${CARPETA}/${id}.json`, directory: 'EXTERNAL', encoding: 'utf8' });
      const ficha = JSON.parse(data);
      Object.assign(ficha, { estado: nuevo, etiqueta_entrenamiento: r.etiqueta_entrenamiento, comparacion: r.comparacion,
        fecha_inspeccion: r.fecha_inspeccion, estado_completado_despues: true });
      await escribir(`${id}.json`, JSON.stringify(ficha, null, 1), true);
    } catch (err) { $('#msg-envio').textContent = `Se actualizó el registro, pero no la ficha: ${err.message}`; }
  }
  actualizarConteo();
});

function base64(bytes) {
  let s = ''; const paso = 0x8000;
  for (let i = 0; i < bytes.length; i += paso) s += String.fromCharCode(...bytes.subarray(i, i + paso));
  return btoa(s);
}

async function escribir(nombre, datos, esTexto) {
  if (Plug.Filesystem) {
    await Plug.Filesystem.writeFile({ path: `${CARPETA}/${nombre}`, data: datos, directory: 'EXTERNAL', recursive: true, ...(esTexto ? { encoding: 'utf8' } : {}) });
    const { uri } = await Plug.Filesystem.getUri({ path: `${CARPETA}/${nombre}`, directory: 'EXTERNAL' });
    return uri;
  }
  const blob = esTexto ? new Blob([datos], { type: 'text/plain' }) : new Blob([Uint8Array.from(atob(datos), c => c.charCodeAt(0))], { type: 'audio/wav' });
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: nombre });
  a.click();
  return nombre;
}

$('#form-etiqueta').addEventListener('submit', async e => {
  e.preventDefault();
  const u = estado.ultima; if (!u) return;
  const form = Object.fromEntries(new FormData(e.target));
  const id = `${form.apiario}_${form.colmena}_${u.fecha.replace(/[-:]/g, '').slice(0, 15)}`.replace(/[^\w.-]/g, '-');
  const registro = {
    id, ...form, fecha_toma: u.fecha, origen: u.origen, features_version: VERSION,
    telefono: navigator.userAgent, microfono: estado.microfono, calidad: u.q,
    qc_ok: problemasCalidad(u.q, u.f).length === 0, features: u.f,
    hora: new Date(u.fecha).toLocaleTimeString('es-AR', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' }),
    etiqueta_entrenamiento: ETIQUETA[form.estado], indice_viento: u.f.ratio_viento,
    prediccion_app: u.pred ?? null, comparacion: comparar(u.pred, form.estado),
    estimacion_experimental: estado.modelos.referencia
      ? { p: predecir(estado.modelos.referencia, u.f), umbral: estado.modelos.referencia.umbral, modelo: estado.modelos.referencia.nombre }
      : null,
  };
  try {
    await escribir(`${id}.wav`, base64(aWav(u.x)), false);
    await escribir(`${id}.json`, JSON.stringify(registro, null, 1), true);
    const t = indice(); t.push({ ...resumenRegistro(registro), enviada: false, ...u.f });
    localStorage.setItem('tomas', JSON.stringify(t));
    localStorage.setItem('ultimo_apiario', form.apiario);
    $('#guardado').textContent = form.estado === 'no_inspeccionada'
      ? `¡Gracias! Toma guardada (${id}). Cuando abras la colmena, completá lo que viste en «Registro de tomas»: así entra al entrenamiento.`
      : `¡Gracias! Esta toma ya suma al dataset del valle (${id}).`;
    actualizarConteo();
  } catch (err) { $('#guardado').textContent = `No se pudo guardar: ${err.message}`; }
});

$('#btn-exportar').addEventListener('click', async () => {
  const t = indice(); if (!t.length) return;
  const cols = [...COLUMNAS, ...NOMBRES];
  const csv = [cols.join(','), ...t.map(r => cols.map(c => JSON.stringify(r[c] ?? '')).join(','))].join('\n');
  const uri = await escribir(`planilla_${Date.now()}.csv`, csv, true);
  if (Plug.Share) await Plug.Share.share({ title: 'Tomas de colmenas', url: uri });
});

$('#btn-enviar').addEventListener('click', async () => {
  const t = indice(), pendientes = t.filter(r => !r.enviada);
  const msg = $('#msg-envio');
  if (!pendientes.length) return;
  if (!Plug.Share || !Plug.Filesystem) { msg.textContent = 'El envío funciona desde la app del teléfono.'; return; }
  try {
    const files = [];
    for (const r of pendientes) for (const ext of ['wav', 'json']) {
      files.push((await Plug.Filesystem.getUri({ path: `${CARPETA}/${r.id}.${ext}`, directory: 'EXTERNAL' })).uri);
    }
    await Plug.Share.share({
      title: 'Tomas de colmenas del VIRCh',
      text: `${pendientes.length} tomas de colmenas grabadas con Monitor de Abeja Reina, para el dataset del valle.`,
      files,
    });
    const ids = new Set(pendientes.map(r => r.id));
    localStorage.setItem('tomas', JSON.stringify(t.map(r => (ids.has(r.id) ? { ...r, enviada: true } : r))));
    msg.textContent = '¡Gracias por sumar tus tomas!';
    actualizarConteo();
  } catch (err) {
    msg.textContent = /cancel/i.test(err.message) ? 'Envío cancelado.' : `No se pudo enviar: ${err.message}`;
  }
});

// ---------------------------------------------------------------- arranque
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => cambiarModo(b.dataset.modo)));
(async () => {
  const ap = localStorage.getItem('ultimo_apiario');
  if (ap) document.querySelector('[name="apiario"]').value = ap;
  await cargarModelos();
  pintarModelos();
  cambiarModo('virch');
  actualizarConteo();
})();

// ---------------------------------------------------------------- carga de varios audios
// La colmena y el estado de la reina se leen del nombre: "Colmena 10 Sin Reina.wav", "colmena_3_con_reina.wav", "C07 sin reina".
// Igual que leer_nombre() en src/nucleo.py. Si el nombre dice "Simulada", la toma se guarda marcada y no entra al modelo.
export function leerNombre(nombre) {
  const base = nombre.replace(/\.[^.]+$/, '').toLowerCase().replace(/[_-]/g, ' ');
  const m = base.match(/colm[a-zñ]*\.?\s*(?:n[º°o]?\s*)?(\d+)/) ?? base.match(/\bc\s?(\d+)\b/);
  const reina = /sin\s*reina|hu[eé]rfan|orfan|queenless/.test(base) ? 'sin' : /con\s*reina|queenright/.test(base) ? 'con' : null;
  return { colmena: m ? Number(m[1]) : null, reina, simulada: base.includes('simulad') };
}

const lote = [];

async function cargarLote(files) {
  lote.length = 0;
  $('#lote').hidden = false; $('#msg-lote').textContent = '';
  const cont = $('#lote-lista');
  cont.innerHTML = '';
  for (const [i, file] of files.entries()) {
    $('#msg-lote').textContent = `Analizando ${i + 1} de ${files.length}: ${file.name}`;
    try {
      const { x } = await leerArchivo(file);
      const q = calidad(x), f = extraer(x), li = limpiar(x, { minimos: false }), fl = li.x ? extraer(li.x) : null;
      lote.push({ file, x, q, f, fl, ...leerNombre(file.name), problemas: problemasCalidad(q, f) });
    } catch (err) {
      lote.push({ file, error: err.message });
    }
    pintarLote();
  }
  $('#msg-lote').textContent = `${lote.filter(l => !l.error).length} audios listos.`;
  $('#lote').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function estimaciones(f, fl) {
  const out = [];
  const v = estado.modelos.virch, r = estado.modelos.referencia;
  if (v && esPerfil(v)) out.push(`suena más distinta que el ${pct(predecir(v, f))} de las colmenas con reina del valle`);
  else if (v && fl) out.push(`${v.nombre.split(' · ')[0]} (valle, sin voz): ${pct(predecir(v, fl))} de señal de orfandad`);
  else if (v) out.push('valle: quedan menos de 10 s sin voz, repetir la toma');
  if (r) out.push(`California: ${pct(predecir(r, f))} de señal de orfandad`);
  return out.join(' · ');
}

function pintarLote() {
  $('#lote-lista').innerHTML = lote.map((l, i) => l.error
    ? `<div class="lote-fila"><div class="lote-nombre">${l.file.name}</div><p class="lote-info">No se pudo leer: ${l.error}</p></div>`
    : `<div class="lote-fila${l.simulada ? ' simulada' : ''}">
        <div class="lote-nombre">${l.file.name}${l.simulada ? '<span class="etiqueta-sim">SIMULADA · no entra al modelo</span>' : ''}</div>
        <p class="lote-info">${num(l.q.duracion_s, 0)} s · ${l.problemas.length ? 'Calidad: ' + l.problemas.join(' ') : 'calidad OK'}<br>${estimaciones(l.f, l.fl)}</p>
        <div class="lote-campos">
          <label>Colmena<input type="number" min="1" inputmode="numeric" data-i="${i}" data-campo="colmena" value="${l.colmena ?? ''}"></label>
          <div class="reina-sel" role="radiogroup" aria-label="Reina">
            <label><input type="radio" name="reina-${i}" value="con" data-i="${i}" data-campo="reina" ${l.reina === 'con' ? 'checked' : ''}>Con reina</label>
            <label class="sin"><input type="radio" name="reina-${i}" value="sin" data-i="${i}" data-campo="reina" ${l.reina === 'sin' ? 'checked' : ''}>Sin reina</label>
          </div>
        </div></div>`).join('');
}

$('#lote-lista').addEventListener('change', e => {
  const { i, campo } = e.target.dataset; if (i == null) return;
  lote[i][campo] = campo === 'colmena' ? (e.target.value ? Number(e.target.value) : null) : e.target.value;
});

$('#btn-guardar-lote').addEventListener('click', async () => {
  const msg = $('#msg-lote');
  const validos = lote.filter(l => !l.error);
  const faltan = validos.filter(l => !l.colmena || !l.reina);
  if (faltan.length) { msg.textContent = `Completá colmena y reina de: ${faltan.map(l => l.file.name).join(', ')}.`; return; }
  const t = indice(), ya = new Set(t.map(r => r.archivo).filter(Boolean));
  const hoy = new Date().toISOString().slice(0, 10).replace(/-/g, '');
  const apiario = `Carga${hoy}`;
  let n = 0; const repetidos = [];
  try {
    for (const l of validos) {
      const huella = `${l.file.name}|${l.file.size}`;
      if (ya.has(huella)) { repetidos.push(l.file.name); continue; }
      const fecha = new Date(Date.now() + n).toISOString();
      const colmena = `C${String(l.colmena).padStart(2, '0')}`;
      const id = `${apiario}_${colmena}_${fecha.replace(/[-:]/g, '').replace('.', '').slice(0, 18)}`.replace(/[^\w.-]/g, '-');
      const est = l.reina === 'sin' ? 'sin_reina' : 'con_reina';
      const registro = {
        id, apiario, colmena, estado: est, simulada: l.simulada, archivo: huella,
        fecha_toma: fecha, origen: `carga_app:${l.file.name}`, features_version: VERSION,
        notas: 'Cargado desde la app; colmena y estado leídos del nombre del archivo.' + (l.simulada ? ' SIMULADA: no entra al modelo.' : ''),
        telefono: navigator.userAgent, microfono: null, calidad: l.q, qc_ok: l.problemas.length === 0, qc_problemas: l.problemas, features: l.f,
      };
      await escribir(`${id}.wav`, base64(aWav(l.x)), false);
      await escribir(`${id}.json`, JSON.stringify(registro, null, 1), true);
      t.push({ id, apiario, colmena, estado: est, simulada: l.simulada, archivo: huella, fecha_toma: fecha, qc_ok: registro.qc_ok, enviada: false, ...l.f });
      ya.add(huella); n++;
    }
    localStorage.setItem('tomas', JSON.stringify(t));
    msg.textContent = `${n} ${n === 1 ? 'toma guardada' : 'tomas guardadas'} en el dataset del valle.` +
      (repetidos.length ? ` Ya estaban: ${repetidos.join(', ')}.` : '');
    actualizarConteo();
  } catch (err) { msg.textContent = `No se pudo guardar: ${err.message}`; }
});
