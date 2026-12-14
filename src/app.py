"""App Gradio: diagnóstico de presencia de reina con el modelo BeeAudio (California).

Uso:  python src/app.py   → abre http://127.0.0.1:7860
"""
import gradio as gr
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modelo import UMBRAL_DEFAULT, cargar_modelo, predecir_archivo

XGB, SCALER = cargar_modelo()
COLS = list(SCALER.feature_names_in_)


def fuera_de_distribucion(feats):
    """% de features a más de 3 desvíos del promedio de entrenamiento (California)."""
    x = pd.DataFrame([feats])[COLS].to_numpy()[0]
    z = (x - SCALER.mean_) / SCALER.scale_
    return float((np.abs(z) > 3).mean() * 100)


def diagnosticar(ruta_audio, umbral):
    if ruta_audio is None:
        return "Subí o grabá un audio.", None
    p_sin, feats, y, sr = predecir_archivo(ruta_audio, XGB, SCALER)
    pct_ood = fuera_de_distribucion(feats)

    if p_sin >= umbral:
        estado = "🔴 POSIBLE AUSENCIA DE REINA — conviene revisar la colmena"
    else:
        estado = "🟢 Sin señales de orfandad"

    if pct_ood > 20:
        aviso = (f"⚠️ {pct_ood:.0f}% de las características están fuera del rango que el modelo "
                 "vio en California. El resultado NO es confiable para este audio.")
    elif pct_ood > 5:
        aviso = f"⚠️ {pct_ood:.0f}% de las características fuera de rango: tomar con cautela."
    else:
        aviso = "El audio es parecido a los de entrenamiento."

    texto = (
        f"{estado}\n\n"
        f"Probabilidad estimada sin reina: {p_sin*100:.1f}%  (umbral: {umbral*100:.0f}%)\n"
        f"Duración analizada: {len(y)/sr:.0f} s\n\n"
        f"{aviso}\n\n"
        "── Métricas acústicas ──\n"
        f"Energía 0-500 Hz:    {feats['energia_0_500hz']:.3f}\n"
        f"Energía 1-2 kHz:     {feats['energia_1000_2000hz']:.3f}\n"
        f"Ratio alta/baja:     {feats['ratio_alta_baja']:.3f}\n"
        f"Centroide espectral: {feats['centroid_mean']:.0f} Hz\n\n"
        "Modelo entrenado con BeeAudio (California). Las probabilidades no están "
        "calibradas: sirven para ordenar colmenas, no como porcentaje exacto."
    )

    fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 1]})
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000), ref=np.max)
    img = librosa.display.specshow(mel, sr=sr, x_axis="time", y_axis="mel", fmax=8000, ax=ax[0])
    ax[0].set_title("Espectrograma de Mel")
    fig.colorbar(img, ax=ax[0], format="%+2.0f dB")
    ax[1].bar(["Sin reina"], [p_sin * 100], color="#e63946" if p_sin >= umbral else "#2a9d8f")
    ax[1].axhline(umbral * 100, color="gray", linestyle="--", label="umbral")
    ax[1].set_ylim(0, 100)
    ax[1].set_ylabel("%")
    ax[1].legend()
    fig.tight_layout()
    return texto, fig


demo = gr.Interface(
    fn=diagnosticar,
    inputs=[
        gr.Audio(label="Grabá o subí ~60 s de audio de la colmena (piquera)", type="filepath"),
        gr.Slider(0.05, 0.95, value=UMBRAL_DEFAULT, step=0.05,
                  label="Umbral de alerta sobre P(sin reina) — más bajo = más sensible"),
    ],
    outputs=[gr.Textbox(label="Diagnóstico", lines=18), gr.Plot(label="Audio y resultado")],
    title="🐝 ¿Tiene reina? — Monitor acústico de colmenas (VIRCh)",
    description="Trabajo final — Ciencia de Datos. Modelo de prueba entrenado con datos de California.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
