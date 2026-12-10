<p align="center"><img src="brand/qiro-logo-horizontal.svg" alt="QiroOCR" width="420"></p>

<p align="center"><b>Extrae subtítulos incrustados de vídeo a archivos ASS y SRT editables — más rápido que el tiempo real en GPU o CPU.</b><br>
Motores Rápido y Completo ONNX/PaddleOCR · validación local ONNX QiroJudge y QiroSign · autodetección rápida en CPU · búsqueda exacta al fotograma · soporte multidioma · Web Studio y editor de subtítulos</p>

<p align="center"><a href="README.md">English</a> · <a href="docs/GUIA.es.md">Guía de uso</a> · <a href="#comparativa">Comparativa</a> · <a href="CHANGELOG.md">Registro de cambios</a> · <a href="LICENSE">Licencia No Comercial</a></p>

![Vista Resultados: las líneas extraídas junto al vídeo, con el subtítulo dibujado sobre el fotograma](docs/screenshots/es/results.png)

## Qué hace

QiroOCR lee el texto dibujado en los fotogramas de un vídeo (*hardsubs*) y genera archivos `.ass` y `.srt` editables, con tiempos exactos al fotograma. Pensado para chino y flujos multidioma (incluidos español, inglés, japonés, coreano, ruso, francés, alemán, italiano, portugués y más), funciona 100 % sin conexión por defecto.

- **Hasta 17× más rápido que el tiempo real (sin conexión).** El motor **Rápido v2** de v4.1.0 combina segmentación por fotogramas clave, **ONNX PP-OCRv5** local y **QiroJudge Vision** para extraer un episodio completo 1080p de 20 minutos en **1,2 min en GPU** (0 perdidas, 0 sobrantes, 99,2 % texto exacto) o **2,2 min solo en CPU**.
- **Modo Completo fotograma a fotograma.** Decodifica una sola vez con ONNX o PaddleOCR en GPU/CPU, perfiles de rendimiento (*Automático*, *Máximo*, *Equilibrado*, *Portátil*), paralelismo por bloques, postprocesado anti-fusión (diálogos recentrados, cambios sostenidos de etapa, pares cortos distintos) y afinado exacto de bordes.
- **Autodetección de zona de diálogo.** Localiza bandas de subtítulos en ~1–3 s en CPU desde **Preparar → Autodetectar** o `--auto-zone` en CLI.
- **Validación visual local y detección rápida de carteles (`~8,6 MB`).** **QiroJudge Vision** (~4 MB ONNX) valida lecturas dudosas en CPU sin configuración externa, y **QiroSign Vision** (~4 MB ONNX) detecta rótulos, títulos y texto vertical. También admite modelos opcionales **OneJev** GGUF.
- **OCR y validación multidioma nativos.** Modelos de reconocimiento y perfiles lingüísticos dedicados para chino, español (corrección automática de `¡¿` y caché sensible a tildes), inglés, japonés, coreano, cirílico, latín, árabe y devanagari.
- **Desplazamiento exacto al fotograma.** Búsqueda exacta por PTS al estilo SnapCue con caché GOP en anillo, precarga en reposo y superposición escalada en caché tanto en la ventana principal como en el editor.
- **Segundas opiniones opcionales (desactivadas por defecto).** **Google Lens** aislado (`venv-lens`) relee caracteres poco frecuentes; **Gemini** / **Gemini Decision** permite revisar diálogos y buscar carteles usando tu propia clave de API.
- **Apertura directa y trabajo por lotes.** Abre `.ass` / `.srt` directamente en tu aplicación predeterminada con **Abrir subtítulo**, abre varios episodios en pestañas dentro de una misma ventana persistente o usa **QiroOCR Web Studio** (`python -m qiroocr.web`) desde el navegador.
- **Interfaz principal en inglés con traducción completa al español (`v4.1.0`).** Lanzador nativo en Rust (`QiroOCR.exe`) con carga diferida instantánea e importación/exportación de estilos Aegisub.

## Capturas

| | |
|---|---|
| ![Vista Preparar](docs/screenshots/es/prepare.png) **Preparar**: autodetecta o dibuja zonas, define tramos y ajusta estilos. | ![Vista Editor](docs/screenshots/es/editor.png) **Editor**: edita texto, tiempos y posición con vista previa y **Abrir subtítulo**. |
| ![Estilo de zona](docs/screenshots/es/style.png) **Estilo de zona**: fuente, colores, contorno, alineación y márgenes, o importa de Aegisub. | ![Resumen](docs/screenshots/es/summary.png) **Resumen**: tiempos por fase y acceso directo para **Abrir .ass / .srt**. |
| ![Ajustes de extracción](docs/screenshots/es/settings-extraction.png) **Ajustes → Extracción**: motores Completo/Rápido, perfiles, ONNX/CUDA/DirectML. | ![Ajustes de validación](docs/screenshots/es/settings-validation.png) **Ajustes → Validación**: QiroJudge Vision ONNX incluido, OneJev/Gemini opcionales. |
| ![Ajustes de Lens y Gemini](docs/screenshots/es/settings-lens-gemini.png) **Ajustes → Lens y Gemini**: opciones del repaso remoto y límites. | ![Cola de producción](docs/screenshots/es/queue.png) **Cola de producción**: varios episodios en pestañas dentro de una única ventana. |

Las capturas usan el clip sintético que genera `scripts/make_demo_video.py`.

## Modos de procesamiento

| Modo | Qué se ejecuta | Cuándo usarlo |
|---|---|---|
| **Rápido (Sin conexión / QiroJudge + ONNX)** | Segmentación por fotogramas clave + ONNX PP-OCRv5 local + QiroJudge Vision | **Recomendado.** ~1,2 min/ep en GPU, ~2,2 min/ep en CPU, 100 % local, ~99,2 % texto exacto. |
| **Completo (ONNX / PaddleOCR + QiroJudge)** | OCR frame a frame + lógica anti-fusión + afinado de bordes + QiroJudge | Máxima precisión (~99,6 % exacto) en fundidos complejos o cambios rápidos. ~1,4 min/ep en GPU. |
| **+ Google Lens (Selectivo)** | Añade relectura aislada (`venv-lens`) solo en líneas dudosas o marcadas | Caracteres difíciles para el OCR local. Envía solo recortes seleccionados a Google. |
| **+ Gemini / OneJev** | Revisión opcional con OneJev local (`0.8B`/`4B` GGUF) o Gemini remoto | Pulido editorial final o backends de decisión alternativos. |

## Comparativa

Todas las ejecuciones de QiroOCR v4.1.0 siguientes son **100 % sin conexión** (sin Google Lens ni Gemini, `--no-scan-cache`) en el mismo equipo (**AMD Ryzen 7 7700X, NVIDIA GeForce RTX 5070 12 GB, 32 GB de RAM, Windows 11**) y puntuadas frente a subtítulos de referencia revisados a mano:

### Episodios completos en 1080p (~20 min cada uno)

| Herramienta y modo | Conjunto de prueba | Texto exacto (variantes T/S) | CER emparejadas | Perdidas | Sobrantes | Tiempo ≤ 100 ms | Minutos por episodio |
|---|---|---:|---:|---:|---:|---:|---:|
| **QiroOCR v4.1.0 Rápido (GPU, RTX 5070)** | 2 eps completos (42,7 min, 485 líneas ref.) | **99,18 %** *(98,76 % bruto)* | **0,14 %** | **0** | **0** | **99,59 %** *(0 ms med)* | **1,22 min** *(64 s y 82 s)* |
| **QiroOCR v4.1.0 Rápido (Solo CPU, Ryzen 7 7700X)** | Ep. 1 completo (20,4 min, 303 líneas ref.) | **98,68 %** | **0,22 %** | **0** | **0** | **100,00 %** *(0 ms med)* | **2,21 min** *(132,6 s)* |
| **QiroOCR v4.1.0 Completo (GPU, RTX 5070)** | 2 eps completos (42,7 min, 485 líneas ref.) | **99,59 %** *(99,18 % bruto)* | 0,28 % | **0** | **0** | **98,76 %** *(0 ms med)* | **1,43 min** *(90 s y 81 s)* |
| VideOCR, PP-OCRv5 mobile *(GPU)* | Otro conjunto de 2 eps (641 líneas ref.) | 96,72 % | 0,51 % | 4 | 8 | 97,5 % | 2,4 min |
| VideOCR, PP-OCRv5 server *(GPU)* | Otro conjunto de 2 eps (641 líneas ref.) | 98,91 % | 0,11 % | 5 | 10 | 98,0 % | 3,4 min |
| video-subtitle-extractor, Fast *(GPU)* | Otro conjunto de 2 eps (641 líneas ref.) | 96,25 % | 0,60 % | 6 | 2 | 97,2 % | 2,9 min |
| video-subtitle-extractor, Auto *(GPU)* | Otro conjunto de 2 eps (641 líneas ref.) | 98,13 % | 0,20 % | 6 | 4 | 97,2 % | 3,7 min |

VideOCR y video-subtitle-extractor se puntuaron igual sobre otro par de episodios 1080p de duración parecida: sus filas sirven como referencia, no como comparación directa con QiroOCR. Cada tiempo de QiroOCR sale de un proceso nuevo con la GPU sin otras tareas.

- **Los dos motores terminan un episodio completo en menos de 1,5 min en GPU:** **Rápido v2** tarda **64 s** y **82 s** (303/303 y 182/182 líneas emparejadas, **0 perdidas**, **0 sobrantes**, **99,59 % ≤ 100 ms**); **Completo** tarda **90 s** y **81 s** y da el mejor texto (99,59 % exacto). Ambos necesitan entre la mitad y un tercio del tiempo de VideOCR y video-subtitle-extractor en GPU.
- **Incluso solo en CPU supera a herramientas GPU anteriores:** En un Ryzen 7 7700X sin tarjeta gráfica (`onnx-cpu`), **Rápido v2** procesa el episodio completo de 20,4 min en **132,56 s (2,21 min)** con **0 perdidas**, **0 sobrantes**, **98,68 %** de texto exacto y **100,00 %** de tiempos a ≤ 100 ms (`99,89 %` puntuación global).

### Verificación multiplataforma y solo-CPU (Windows + Debian Linux mediante InstaBox)

| Entorno y muestra | Tiempo pipeline / CLI | Zona automática | Texto exacto | CER (emparejadas) | Exhaustividad / Precisión | ≤ 100 ms | IoU medio | Cortes / Fusiones | Puntuación global |
|---|---|---|---|---|---|---|---|---|---|
| **Windows GPU Completo** (`onnx-cuda`, muestra 1080p de 3 min, 81 líneas ref.) | **25,0 s** (`25,63 s` CLI) | `3,33 s` | **92,59 %** | **3,98 %** | 97,53 % / 98,75 % | **92,41 %** | **0,970** | 0 / 1 | **94,54 %** |
| **Windows solo CPU Completo** (`onnx-cpu`, Ryzen 7 7700X, misma muestra de 3 min) | **48,6 s** (`49,22 s` CLI) | `3,33 s` | 91,36 % | 4,19 % | 97,53 % / 92,94 % | 89,87 % | 0,956 | 0 / 1 | 89,42 % |
| **Linux solo CPU** (4 vCPU AMD EPYC / 7,8 GiB RAM, Debian 13, clip 32 s, 10 líneas ref.) | **4,4 s** (`5,24 s` CLI) | **0,68 s** | **100,00 %** | **0,00 %** | 100,00 % / 100,00 % | **100,00 %** | **0,983** | **0 / 0** | **100,00 %** |

- **Arranque rápido:** `import qiroocr` tarda **~2,5 ms** gracias a las importaciones diferidas; el lanzador nativo en Rust `QiroOCR.exe` compila en modo `release` con LTO.
- **Suites automáticas (`QT_QPA_PLATFORM=offscreen pytest -p no:cacheprovider -q`):**
  - **Windows (`Python 3.11`):** **371 passed, 0 failed**.
  - **Linux solo CPU (Debian 13 en InstaBox, `Python 3.11.17`, `requirements-cpu.txt` + `requirements.txt`):** **371 passed, 3 warnings en 30,88 s**, más `scripts/check_i18n.py` (`Missing (0)`, `Placeholder mismatches (0)`) y `scripts/check_language.py` (`0 potential findings`).

## Primeros pasos (Windows y Linux)

**Instalador para Windows (usuarios finales)**

Descarga `QiroOCR-Setup.exe` desde la [última versión publicada](https://github.com/ImSear/QiroOCR/releases/latest), ejecútalo (asistente en inglés por defecto u opcionalmente en español), abre la app con `QiroOCR.exe` (lanzador nativo en Rust) o desinstálala limpiamente con `Uninstall QiroOCR.exe`.

**Desde el código fuente (Windows)**

1. Para GPU NVIDIA: ejecuta `powershell -ExecutionPolicy Bypass -File .\setup_gpu.ps1` (descarga Python 3.11 si hace falta, crea `venv-gpu`, instala dependencias CUDA de Paddle/ONNX y verifica la GPU). Para instalación solo CPU, DirectML o Linux, consulta [Configuración con GPU o CPU](README_GPU.md).
2. Opcional: `setup_onejev.ps1` (`venv-onejev`) para modelos OneJev GGUF y `setup_lens.bat` (`venv-lens`) para Google Lens aislado. Consulta [QiroJudge, OneJev y Google Lens](README_ONEJEV_LENS.md).
3. Inicia `QiroOCR.exe` o `RUN.bat` (`RUN-debug.bat` para consola con registros).

**Pruébalo** con el clip de demostración: `venv-gpu\Scripts\python.exe scripts\make_demo_video.py demo.mp4`, abre `demo.mp4`, pulsa **Autodetectar** en **Preparar** y pulsa **Extraer**.

**Línea de comandos y Web Studio (Windows / Linux CPU o GPU)**

```powershell
$env:PYTHONPATH = 'src'
venv-gpu\Scripts\python.exe -m qiroocr --cli --video "episodio.mkv" --auto-zone --engine fast
venv-gpu\Scripts\python.exe -m qiroocr --cli --video "episodio.mkv" --auto-zone --device cpu --ocr-backend onnx --ocr-onnx-device cpu --no-lens
venv-gpu\Scripts\python.exe -m qiroocr.web --host 127.0.0.1 --port 8765
```

`python -m qiroocr --cli --help` muestra todas las opciones (motor, perfil de rendimiento, validador, carteles, zona automática, idioma, Lens, Gemini y carpeta de salida).

## Privacidad

QiroOCR funciona 100 % sin conexión por defecto. Solo las funciones que actives contactan con servicios externos:

- **Google Lens** envía a Google los recortes de las líneas seleccionadas mediante un cliente no oficial.
- **Gemini / Gemini Decision** envía a Google recortes, fotogramas o tramos de vídeo con tu propia clave de la API.

Las claves en Windows se guardan en el almacén de credenciales de Windows, no en `config.json`. `config.json` y `sessions/` pueden contener rutas y texto de subtítulos; Git los ignora, y [config.example.json](config.example.json) es un punto de partida limpio.

## Documentación

- [Guía de uso](docs/GUIA.es.md): todas las vistas, modos, Web Studio, atajos y ajustes
- [Configuración con GPU o CPU](README_GPU.es.md) · [QiroJudge, OneJev y Google Lens](README_ONEJEV_LENS.es.md)
- [Arquitectura (inglés)](docs/ARCHITECTURE.md) · [Registro de cambios (inglés)](CHANGELOG.md) · [Cómo contribuir (inglés)](CONTRIBUTING.md) · [Seguridad (inglés)](SECURITY.md) · [Avisos de terceros](THIRD-PARTY-NOTICES.txt)

## Licencia

QiroOCR se distribuye bajo la [QiroOCR Source-Available Non-Commercial License v1.0](LICENSE): libre para usar, inspeccionar e instalar en flujos personales, educativos, académicos o comunitarios sin ánimo de lucro; queda prohibido el uso comercial y la redistribución de versiones modificadas o forks derivados fuera de pull requests aceptados en el repositorio oficial.

La interfaz gráfica utiliza **PySide6-Essentials** (GNU LGPL v3) cargado dinámicamente. Consulta [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt) para ver todas las licencias y atribuciones de terceros.
