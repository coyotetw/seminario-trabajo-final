# App móvil "Colmena Reina"

App Android que funciona sin conexión, con dos modos:

- **Referencia**: el modelo entrenado con BeeAudio (California). Avisa cuando el audio está fuera de su dominio.
- **VIRCh**: control de calidad de la toma (viento, nivel, saturación) y guardado etiquetado para construir el dataset del valle. Si existe `www/modelos/modelo_virch.json`, da una de tres respuestas: probable huérfana, probable con reina o no concluyente.

Todo el cálculo corre en el teléfono: `www/js/features.js` es el gemelo exacto de `src/bee_features.py`, y `www/js/modelo.js` evalúa los árboles XGBoost exportados.

## Modelos

| Archivo | Cómo se genera |
| --- | --- |
| `www/modelos/modelo_referencia.json` | `colab/entrenar_referencia.py` en Colab (usa los 22 GB de BeeAudio en Drive) |
| `www/modelos/modelo_virch.json` | `python src/entrenar_virch.py` con las tomas copiadas del teléfono a `data/virch/tomas/` |

Sin modelos, la app igual funciona: el modo Referencia avisa que falta el modelo y el modo VIRCh queda en modo recolección.

## Verificar paridad Python ⇄ JS

```powershell
$env:PATH = "C:\android-toolchain\node;$env:PATH"; .\.venv\Scripts\python.exe src\experimentos\paridad_features.py
```

## Compilar la APK

Herramientas en `C:\android-toolchain` (Node, JDK 21, Android SDK).

```powershell
$T='C:\android-toolchain'; $env:JAVA_HOME="$T\jdk21"; $env:ANDROID_HOME="$T\sdk"; $env:PATH="$T\jdk21\bin;$T\node;$env:PATH"; cd app; npx cap sync android; cd android; .\gradlew.bat assembleDebug
```

La APK queda en `app/android/app/build/outputs/apk/debug/app-debug.apk`.

## Instalar en el celular

1. Copiá `app-debug.apk` al teléfono (cable, Drive o WhatsApp a vos mismo).
2. Abrilo y aceptá "instalar apps de origen desconocido" para esa app.
3. La primera vez que grabes, aceptá el permiso de micrófono.

Las tomas guardadas quedan en `Android/data/ar.edu.ugr.colmenareina/files/tomas/` (WAV + JSON). El botón "Exportar planilla" comparte un CSV.
