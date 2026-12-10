# Guía de uso de QiroOCR

[English](GUIDE.md) · [Volver al README](../README.es.md)

- [La ventana](#la-ventana)
- [1. Preparar: zonas, tramos y estilos](#1-preparar-zonas-tramos-y-estilos)
- [2. Extraer](#2-extraer)
- [3. Resultados: revisar las líneas](#3-resultados-revisar-las-líneas)
- [4. Editor](#4-editor)
- [Varios episodios: pestañas y cola de producción](#varios-episodios-pestañas-y-cola-de-producción)
- [Sesiones y recuperación](#sesiones-y-recuperación)
- [Archivos de salida](#archivos-de-salida)
- [Web Studio](#web-studio)
- [Ajustes](#ajustes)
- [Atajos de teclado](#atajos-de-teclado)
- [Línea de comandos](#línea-de-comandos)
- [Si algo falla](#si-algo-falla)

## La ventana

Cada episodio se abre en su propia pestaña. La barra superior cambia entre tres vistas —**Preparar** (F2), **Resultados** (F3) y **Editor** (F4)— y contiene el selector de preset, **Gestionar…**, **Resumen** y **Ajustes**. El vídeo está siempre a la izquierda; la barra de reproducción de debajo recorre el vídeo.

## 1. Preparar: zonas, tramos y estilos

![Vista Preparar](screenshots/es/prepare.png)

1. **Abrir video** (Ctrl+O). Admite MKV, MP4 y los demás formatos que lee FFmpeg, también con fotogramas por segundo variables, con búsqueda exacta por PTS y vista previa en caché.
2. **+ Añadir zona** (o pulsa **Autodetectar** para localizar automáticamente las bandas de subtítulos en CPU) y ajusta el rectángulo sobre los subtítulos del fotograma.
   - Arrastra el cuerpo para moverla y los ocho tiradores para redimensionarla; las flechas la mueven 1 px (Shift: 10 px, Ctrl: redimensiona). También puedes escribir `X / Y / W / H`.
   - Supr elimina la zona seleccionada. **Incluir** la desactiva sin borrarla.
3. Añade las zonas que necesites: diálogos abajo, canciones o notas arriba. Todas se recortan del mismo fotograma decodificado, así que más zonas no significan más pasadas por el vídeo.
4. **Tiempo.** Por defecto cada zona usa el rango global (el *Inicio* y *Fin* de encima de las zonas; **Marcar inicio (I)** y **Marcar fin (O)** toman el fotograma actual). Desmarca **Tiempo global** para dar a una zona su propio rango y usa **+ Añadir tramo** para varios tramos, por ejemplo `00:02:00–00:20:00` y `00:23:00–00:30:00`.
   - El hueco entre tramos se salta, no se decodifica: dos tramos cortos cuestan lo que duran.
   - Al extraer, los tramos se ordenan y los que se solapan se funden.
   - Un fin `00:00:00` significa «hasta el final del vídeo» (solo en el último tramo).
5. **Estilo.** El botón **Aa** de cada zona abre su estilo ASS: fuente, tamaño, colores, contorno, sombra, alineación y márgenes. *Importar de Aegisub…* muestra tus catálogos de Aegisub con vista previa; *Guardar en Aegisub…* escribe el estilo de vuelta. Por defecto el estilo se llama como la zona; en cuanto le pones un nombre propio, deja de seguir al de la zona. **Estilo de carteles…** fija el estilo de los carteles detectados.

![Estilo de zona](screenshots/es/style.png)

**Presets.** Un preset es el conjunto de zonas y estilos de una serie. **Gestionar…** crea, duplica, renombra, elimina, importa y exporta presets (`.json`), y exporta de golpe todos sus estilos a Aegisub. Cada preset recuerda su resolución: si abres un vídeo con otra, QiroOCR ofrece reescalar las zonas.

## 2. Extraer

Pulsa **Extraer** (Ctrl+E). La barra de estado muestra la fase, el progreso y el dispositivo. **Detener** conserva todo lo extraído hasta ese momento.

Las fases, en orden:

1. **OCR**: PaddleOCR u ONNX Runtime (o el motor rápido QiroJudge / OneJev + Lens) lee cada zona; los fotogramas repetidos se reutilizan en lugar de volver a leerse.
2. **Fusión y tiempos**: las lecturas se agrupan en líneas (separando diálogos recentrados y cambios sostenidos sin fusiones indebidas) y el inicio y el fin se afinan alrededor de cada cambio.
3. **Carteles**: barrido opcional del fotograma completo en busca de carteles y títulos (con QiroSign Vision incluido).
4. **Validación**: revisión local por defecto con el clasificador ONNX incluido QiroJudge Vision (~4 MB en CPU), o de forma opcional con OneJev o Gemini Decision (ver [Ajustes → Validación](#validación)).
5. **Google Lens**: relectura opcional de las líneas de baja confianza.
6. **Limpieza y agrupación**: quita el texto en una escritura que no toca y une las frases que el OCR partió.
7. **Gemini**: revisión opcional del texto y búsqueda de carteles.

**Resumen** muestra, para la última extracción, cuántas líneas confirmó, cambió o quitó cada fase y cuánto tardó.

![Resumen](screenshots/es/summary.png)

## 3. Resultados: revisar las líneas

![Vista Resultados](screenshots/es/results.png)

- **Al seleccionar una línea, el vídeo salta a su primer fotograma**, para comprobarla contra la imagen.
- **Ver subtítulo** dibuja los subtítulos sobre el vídeo con su estilo real. Siguen a la reproducción; si hay dos zonas en pantalla a la vez, se dibujan las dos. Arrastra el subtítulo seleccionado para moverlo, o su tirador de esquina para cambiar el tamaño: el cambio se escribe en los estilos del preset.
- **Colores de fila:** verde = confianza alta o confirmada · ámbar = dudosa, discrepancia entre motores o corregida a mano · rojo = confianza muy baja o marcada para revisar.
- **Filtros:** zona, *Tipo* (diálogo o cartel), *Validación* (confirmadas, revisar, pendientes, fallidas) y **Sólo dudosas**.
- **Dos lecturas.** Cuando Google Lens leyó algo distinto que PaddleOCR, la columna *Origen* muestra `⇄`: un clic alterna entre ambas. **Lens en todas** y **PaddleOCR en todas** lo aplican en bloque. Las dos lecturas se conservan siempre.
- **Original** devuelve el texto y los datos de la línea tal como se extrajeron.
- **Nada se borra de verdad.** Lo que quitan la limpieza, la agrupación o la validación sigue en la tabla: marca **Eliminadas** para verlas tachadas y **Restaurar** para recuperarlas.
- **Ordena** pulsando cualquier cabecera; los archivos se escriben siempre por orden de tiempo.
- **Selecciona varias líneas** (Ctrl/Shift) para **Agrupar**las en una (eligiendo qué texto se queda) o **Eliminar**las.
- **Sugerencias (N)** lista las frases partidas que no se unieron solas; acepta o descarta cada una.
- **Reintentar Lens (N)** aparece si fallaron llamadas a Lens; reenvía solo esas líneas.
- **Limpiar** vuelve a pasar la limpieza por idioma sin repetir el OCR.
- **Guardar archivos** (Ctrl+S) escribe el `.ass` y el `.srt` con tus correcciones.
- **Abrir subtítulo** abre directamente el `.ass` o `.srt` generado con tu aplicación predeterminada del sistema (disponible también en **Resumen** y **Editor**).

## 4. Editor

![Vista Editor](screenshots/es/editor.png)

Un editor al estilo de Aegisub para el repaso final: el vídeo con el subtítulo encima, la tabla de líneas, y el texto, inicio, fin, duración y caracteres por segundo de la línea actual.

- **[** / **]** (o Ctrl+3 / Ctrl+4) fijan el inicio o el fin en el fotograma actual.
- **Partir** (Ctrl+D), **unir** (Ctrl+M), **duplicar** (Ctrl+Shift+D), **insertar** (Insert) y **eliminar** (Supr) líneas.
- **Desplazar líneas** (Ctrl+I) mueve las líneas seleccionadas un tiempo o un número de fotogramas.
- **Ajustar el fin al siguiente** (Ctrl+Shift+S) cierra huecos pequeños; **Reproducir línea** (Ctrl+P) reproduce solo la línea actual.
- Deshacer y rehacer completos (Ctrl+Z / Ctrl+Y). **Abrir subtítulo** abre el `.ass` o `.srt` actual con tu programa predeterminado; **Atajos** muestra la lista completa; **Volver** regresa a los resultados.

## Varios episodios: pestañas y cola de producción

**+ Nuevo episodio** (Ctrl+T) abre uno o varios vídeos dentro de la misma ventana principal persistente, cada uno en su pestaña con sus zonas, resultados y sesión. Marca **Misma configuración en todas las pestañas** para que todas usen los presets, zonas y ajustes de la primera, cómodo para una temporada entera.

**Añadir a la cola** / **Añadir todas a la cola** meten episodios en la **Cola de producción** (Ctrl+Shift+Q). La cola extrae un episodio cada vez en el dispositivo de OCR mientras las fases posteriores del anterior siguen en marcha. Ordénala con **▲ Subir** / **▼ Bajar**, páusala, ve a la pestaña de un episodio o limpia los terminados.

![Cola de producción](screenshots/es/queue.png)

## Sesiones y recuperación

El avance se guarda solo en `sessions/`: cada 20 segundos durante el OCR (configurable), al terminar cada fase, al corregir a mano, al detener y al cerrar la ventana. Al volver a abrir el mismo vídeo se ofrece:

| Situación | Opciones |
|---|---|
| Se cortó durante el OCR | **Continuar desde ahí** · Sólo recuperar lo extraído · Empezar de cero |
| Terminó, o se cortó en una fase posterior | **Recuperar** · Ignorar |

«Continuar desde ahí» reanuda en el fotograma siguiente en vez de repetir el vídeo; el resultado es el mismo que de un tirón. La sesión guarda ambas lecturas, la confianza, las líneas eliminadas con su motivo, las marcas de revisión y el estado de Lens, así que tras recuperar puedes seguir cambiando de origen, restaurando y reintentando Lens. Hay un archivo por vídeo y preset; se conservan los diez más recientes.

## Archivos de salida

- **`<vídeo>.ass`**: un estilo real por zona, carteles con su posición y el vídeo enlazado en `[Aegisub Project Garbage]`, de modo que Aegisub lo abre con el vídeo cargado.
- **`<vídeo>.srt`**: todas las zonas juntas, en texto plano.

Los formatos y la carpeta (junto al vídeo o una carpeta fija) se eligen en **Ajustes → Salida**.

## Web Studio

QiroOCR v4.1.0 incluye un servidor local Web Studio con interfaz en el navegador y cola de trabajos en segundo plano:

```powershell
$env:PYTHONPATH = 'src'
venv-gpu\Scripts\python.exe -m qiroocr.web --host 127.0.0.1 --port 4790 --data-dir web_data
```

Abre `http://127.0.0.1:4790` en tu navegador para enviar trabajos, seguir el progreso y descargar los `.ass` / `.srt` generados.

## Ajustes

![Ajustes de extracción](screenshots/es/settings-extraction.png)

### General
La interfaz inicia en inglés por defecto (cambiable a español en Ajustes; la app se reinicia para aplicarlo), junto con las opciones más usadas de todas las páginas.

### Extracción
- **Idioma** de los subtítulos (OCR multilingüe para chino simplificado/tradicional, japonés, coreano, inglés, español, francés, alemán, ruso y más; cada zona puede sobrescribir el idioma global).
- **Motor:** *PaddleOCR* / ONNX Runtime (motor completo) o *Rápido (QiroJudge Vision + Google Lens)* (admite validación selectiva y modo sin conexión con ONNX sin llamadas remotas).
- **Perfil de rendimiento:** `auto`, `max`, `balanced` o `laptop` para escalar lotes y trabajadores según tu equipo.
- **Modelos de OCR:** *Automático*, *Precisos (server)* o *Rápidos* (detector ligero, muchas veces más rápido en el procesador). **Aceleración del OCR rápido:** procesador (ONNX Runtime), tarjeta gráfica mediante DirectML, o PaddleOCR.
- **Dispositivo:** Automático, GPU o CPU, y **Diagnosticar GPU**.
- Confianza mínima, similitud entre fotogramas, fusión de duplicados, fotogramas a saltar, umbrales de imagen similar y filtro de brillo.
- **Detectar carteles** (`QiroSign Vision`, clasificador CPU incluido de ~4,6 MB) con barrido en el rango global o en tramos personalizados e intervalo configurable.

### Validación

![Ajustes de validación](screenshots/es/settings-validation.png)

- **Usar validación visual** y elegir el modelo de decisión: **QiroJudge Vision** (clasificador ONNX local incluido de ~4 MB en CPU), OneJev opcional (`0.8B` / `4B`), *Gemini Decision*, o un modelo propio GGUF o servidor.
- **Modo de revisión:** *Completa* consulta todas las líneas; *Selectiva* solo los parpadeos y los casos dudosos, con el mismo resultado en nuestras pruebas y menos tiempo.
- **Comprobar el idioma visible**, **Apartar símbolos y letras sueltas sin respaldo visual**, **Autocorregir con validación visual** y qué hacer si el modelo falla (pausar o continuar).
- **Probar QiroJudge** / **Probar OneJev** y **Comprobar requisitos** verifican el backend de validación configurado sobre recortes de muestra.

### Lens y Gemini

![Ajustes de Lens y Gemini](screenshots/es/settings-lens-gemini.png)

- **Usar Google Lens:** umbral de confianza (se releen las líneas por debajo; 100 % las relee todas), tope de llamadas y pausa, opciones del recorte, reintentos, tiempo de espera y cuándo abandonar. **Probar conexión** comprueba el proceso de Lens.

  > La confianza de PaddleOCR mide lo seguro que está, no si acertó: una lectura equivocada puede tener un 97 %. Sube el umbral (95–100 %) para cazar más errores a cambio de más llamadas.

- **Usar Gemini:** clave de la API (**Probar clave**), modelo, *Corregir errores en el texto de los diálogos*, *Añadir carteles que falten*, origen (vídeo subido al empezar o fotogramas sueltos) y rango (el de la extracción, el vídeo completo o tramos propios). Opcionalmente guarda lo que detectó Gemini en `.gemini.ass`.

Si un servicio remoto falla, la extracción sigue con el resultado local y las líneas afectadas quedan pendientes para reintentar.

### Salida
Formatos (`.ASS con estilos`, `.SRT de texto simple`), formato de los carteles (simple o posición exacta), carpeta de destino y guardado automático de la sesión (intervalo, cuántas conservar y archivos parciales).

### Avanzado
- **Limpiar al terminar la extracción:** detecta las líneas cuya escritura no es la esperada (los números no cuentan), las relee con Lens y después las corrige, las elimina (de forma reversible) o las marca para revisar.
- **Buscar frases partidas:** une eventos de pocos fotogramas que pertenecen a la misma frase, eligiendo la lectura que contiene a las demás. *Unir diálogos partidos comprobando el video* revisa todos los fotogramas de los huecos cortos antes de unir lecturas idénticas. *Mostrar sugerencias de unión* manda los casos dudosos a **Sugerencias**.

Cada zona puede sobrescribir el idioma y los umbrales globales; si los deja vacíos, hereda los generales.

## Atajos de teclado

| Acción | Atajo |
|---|---|
| Abrir vídeo / pestaña de episodio nueva | Ctrl+O / Ctrl+T |
| Extraer · Guardar archivos | Ctrl+E · Ctrl+S |
| Preparar · Resultados · Editor | F2 · F3 · F4 |
| Reproducir / pausar | Espacio |
| Un fotograma atrás / adelante | ← / → |
| 10 s atrás / adelante | Shift+← / Shift+→ |
| Subtítulo anterior / siguiente | Ctrl+← / Ctrl+→ |
| Marcar inicio / fin en el fotograma actual | I / O |
| Ir al inicio / fin | Shift+I / Shift+O |
| Cola de producción | Ctrl+Shift+Q |

Los atajos ceden la tecla al control que tiene el foco cuando la necesita (un espacio al escribir un nombre, las flechas dentro de la tabla). Los atajos del editor están en [Editor](#4-editor).

## Línea de comandos

```powershell
$env:PYTHONPATH = 'src'
venv-gpu\Scripts\python.exe -m qiroocr --cli --video "episodio.mkv" --preset "Mi serie"
venv-gpu\Scripts\python.exe -m qiroocr --cli --video "episodio.mkv" --auto-zone --device cpu --no-lens
venv-gpu\Scripts\python.exe -m qiroocr --cli --video "episodio.mkv" --zone 800,1830,2240,190 --start 00:02:20 --end 00:20:45
```

Opciones útiles: `--engine paddle|completo|fast`, `--profile auto|max|balanced|laptop`, `--auto-zone`, `--no-validation`, `--decider qirojudge|onejev-0.8b|onejev-4b|gemini`, `--lens` / `--no-lens`, `--gemini` / `--no-gemini`, `--signs` / `--signs-only` / `--sign-interval <s>` / `--no-signs`, `--normalize-script none|simplified`, `--out <carpeta>`, `--srt-only`, `--device auto|gpu|cpu`, `--ocr-backend auto|onnx|paddle`, `--ocr-onnx-device auto|dml|cpu`. `--help` muestra la lista completa.

## Si algo falla

- **Los errores** se guardan en `crash.log` junto a la app con la traza completa, incluidos los fallos nativos. `RUN-debug.bat` abre la app con consola.
- **No se usa la tarjeta gráfica:** Ajustes → Extracción → **Diagnosticar GPU**, y `reports\paddle-worker.log`.
- **OneJev no arranca:** Ajustes → Validación → **Comprobar requisitos**, y `reports\onejev-*.log`. El clasificador **QiroJudge** incluido funciona directamente en CPU con ONNX Runtime sin servidor externo.
- **Lens falla:** vuelve a ejecutar `setup_lens.bat`. Lens vive en su propio entorno (`venv-lens`) porque sus dependencias chocan con otros entornos OCR: nunca instales `chrome-lens-py` en `venv-gpu`.
