# AGENTS.md

Guía para agentes que trabajan en este repositorio.

## Comandos

- Ejecutar la suite de tests: `python -m unittest discover -s tests -v`
- Ejecutar el CLI: `python -m core.cli "texto"` (ver README.md para ejemplos)
- No hay dependencias externas de ejecución: la aplicación usa solo la biblioteca estándar (Python >= 3.10). `setuptools` se usa solo como backend de build/instalación; no añadir dependencias de ejecución sin preguntar antes.
- Los tests deben ejecutarse desde la raíz del repositorio para que los imports (`core.*`, `jargon_data`) resuelvan.

## Estructura

- `jargon_data.py` — datos fuente de verdad: `TOPICS` (8 temas), `JARGON` (ES→EN), `DATA_VERSION` y `compute_data_version()`.
- `core/preprocessing.py` — normalización (NFC, plegado de diacríticos) y matching con límites de palabra y acrónimos; `scan_text()` tokeniza el texto una vez (índice invertido) y `term_tokens()`.
- `core/variants.py` — variantes morfológicas conservadoras (Fase 1a): plurales EN/ES y formas verbales EN para términos de una sola palabra, con denylists de bases ambiguas (`turkey`/`llama`/`prompt`/`grant`/`bias`/`balance`/`exchange`/...).
- `core/topic_scorer.py` — `TopicScore` (dataclass frozen), protocolo `TopicScorer`, `Concept`, `TopicIndex` (con índice invertido `word_index`/`acro_index`/`phrases` + `match(scan)`).
- `core/keyword_scorer.py` — `KeywordTopicScorer` (cobertura) y `build_index()`.
- `core/tfidf_scorer.py` — `TFIDFTopicScorer` (coseno TF-IDF).
- `core/ensemble_scorer.py` — `EnsembleTopicScorer` (mezcla ponderada keyword + TF-IDF).
- `core/topic_filter.py` — `TopicFilter`, fachada pública.
- `core/cli.py` — CLI + procesamiento por lotes (`python -m core.cli`).
- `core/__init__.py` — exports de la API pública (`TopicFilter`, scorers, `TopicScore`, `TopicScorer`, `build_index`).
- `tests/` — suite `unittest`.

## Convenciones y decisiones de diseño

- Todo scorer implementa el protocolo `TopicScorer.score(text) -> List[TopicScore]`; es el punto de extensión.
- `TopicScore`: `topic`, `coverage` (fracción de conceptos propios matcheados), `count` (conceptos distintos), `score` (escalar de ranking: coverage para keyword, coseno para TF-IDF), `matched_terms`.
- Matching por clases de término:
  - Acrónimo (token >= 2 mayúsculas puras): case-sensitive, palabra completa, sobre el texto original (`AI` no matchea "said").
  - Palabra/frase: case-insensitive, palabra completa, sobre texto NFC + diacríticos plegados (`near` no matchea "nearly"; `política` matchea `politica`).
  - Los límites usan lookarounds `(?<!\w)...(?![\w/-])` para soportar términos con dígitos (`IBEX 35`, `GPT-4`) y para no matchear dentro de compuestos con guion/barra (`gpt-4` no matchea `gpt-4-turbo`).
- `Concept` puede tener forma palabra + acrónimo (`Near`/`NEAR`): cuenta una sola vez (no doble contar).
- Un concepto puede pertenecer a varios temas ("exchange" → cryptocoins + financing); los conceptos se deduplican por clave normalizada.
- Matching Fase 1 (relajación, sin cambiar el matcher exacto):
  - 1a — cada forma palabra de un solo token recibe variantes morfológicas conservadoras (`Migrant` → `Migrants`, `token` → `tokens`) como *formas superficiales extra* del mismo concepto: nunca crean conceptos nuevos, así que denominadores de coverage y counts no cambian. Denylists en `core/variants.py` bloquean bases ambiguas (`turkeys`, `jordans`, `llamas`, `prompted`, `granted`, `biased`, `balanced`, `marketing`, `interesting`...).
  - 1b — un acrónimo puede matchear en minúscula SOLO con co-ocurrencia contextual: hace falta otro concepto del mismo tema ya matcheado. Preserva la regla de AGENTS.md de que `near` (minúscula) no dispara por sí solo.
  - 1c — el matching ya no escanea regex por concepto: `scan_text()` tokeniza el texto una vez y `TopicIndex.match(scan)` hace lookup por token en el índice invertido (word/acronym/phrases). ~40× más rápido; el comportamiento del límite `(?<!\w)...(?![\w/-])` se reproduce tokenizando con `\w+` y bloqueando tokens seguidos de `-`/`/`.
- `TopicFilter.from_topics(TOPICS, JARGON, scorer_factory=...)` es la API pública recomendada; `build_index` enriquece con JARGON (ES→EN).
- Estilo: type hints, dataclasses, sin comentarios salvo docstrings, siguiendo el estilo existente.

## Gotchas

- Heredocs en PowerShell corrompen acentos (mojibake). Para scripts de prueba con acentos, usar la herramienta Write en un archivo en vez de texto inline.
- `docling` está instalado pero falla en Windows (torch `c10.dll`): la extracción de PDFs usa `pdftotext`.
- Windows usa cp1252 por defecto en consola: `python -m core.cli --json` con caracteres fuera de cp1252 (emojis, nombres de archivo no latinos) puede lanzar `UnicodeEncodeError` — `core/cli.py` reconfigura la entrada/salida a UTF-8; mantenerlo.
- Archivos de entrada con codificación cp1252/latin-1 se leen con `errors="replace"` (pueden perder acentos); para texto UTF-8 son fiables.

## Datos (`jargon_data.py`)

- 8 temas: `cryptocoins, financing, international, spain, research, ai, geospatial, demographics`.
- Añadido el tema `demographics` (2026-08): inmigración/migración/población/demografía (`Immigration`/`Inmigración`, `Migration`/`Migración`, `Population`/`Población`, `Fertility Rate`/`Tasa de fertilidad`, `Birth Rate`/`Tasa de natalidad`, `Life Expectancy`/`Esperanza de vida`, etc.). Motivo: titulares de demografía/inmigración quedaban sin tema.
- Acotados los temas `cryptocoins` (404→72 términos) y `spain` (244→57) a ~30 conceptos generales por tema (2026-08): `cryptocoins` quedó con `Bitcoin`/`Ethereum`/`Token`/`NFT`/`Stablecoin`/`Blockchain`/`Smart Contract`/`DeFi`/`Exchange`/`Wallet`/`Mining`/`Staking`/`Halving`/`Fork`/`Market Cap`/`Liquidity`/`Volatility`/`Bullish`/`Bearish`/`Long position`/`Short position`/`Stop Loss`/`Take-Profit`/`Yield`/`Trading` (+ ES) y sus traducciones; `spain` con `Spain`/`España`/`Gobierno de España`/`Congreso de los Diputados`/`Senado`/`Constitución Española`/`Monarquía`/`Rey de España`/`Presidente del Gobierno`/`Comunidad Autónoma`/`Cataluña`/`País Vasco`/`Madrid`/`Barcelona`/`IBEX 35`/`IVA`/`Banco de España`/`PSOE`/`PP`/`Podemos`/`Vox`/`El País`/`El Mundo` (+ ES). Motivo: listas sobredimensionadas con términos de una palabra que disparaban falsos positivos en texto cotidiano. Total actual tras deduplicar formas normalizadas: 1036 términos en `TOPICS` (8 temas); `JARGON` tiene 910 entradas tras eliminar 281 entradas totalmente huérfanas (ni la clave ni el valor pertenecían al léxico normalizado). Las 5 traducciones activas que añaden conceptos fuera de `TOPICS` son intencionales y están allowlisted en tests. Re-añadidos los tickers principales (`BTC`/`ETH`/`SOL`/`XRP`/`DOGE`/`ADA`/`LTC`/`BNB`/`USDT`/`USDC`/`DOT`/`AVAX`/`LINK`) como acrónimos (2026-08): la reducción los había dejado huérfanos en `JARGON` (sus claves seguían ahí pero sin concepto destino), y cabeceras reales tipo `"...2,628 $BTC($165.07M)"` dejaban de detectar cryptocoins. El matcher case-sensitive + regla 1b (minúscula solo con co-ocurrencia) evita que `sol`/`link`/`doge` minúsculas disparen en texto cotidiano. Añadido un bloque de política global/EE.UU. al tema `international` (2026-08): `Trump`, `President`/`Presidente`, `Election`/`Elecciones`, `White House`/`Casa Blanca`, `Congress`/`Congreso`, `Senate`/`Senado`, `Campaign`/`Campaña` (+ claves JARGON ES→EN). Motivo: cabeceras reales de política (`"TRUMP SELLS EARLY ACCESS TO HIS POSTS"`) quedaban sin tema; el tema candidato natural es `international`. Nota: `Senado`/`congreso` quedan compartidos o solapados con `spain` (`El Senado...`/`Congreso de los Diputados`), que sigue ganando el top-1 en cabeceras españolas.
- Añadidos al tema `international` (2026-08): países de Oriente Medio (`Qatar`/`Catar`, `Oman`/`Omán`, `Iraq`/`Irak`, `Jordan`/`Jordania`, `Israel`, `Kuwait`, `Saudi Arabia`/`Arabia Saudita`, `Bahrain`/`Baréin`, `Egypt`/`Egipto`, `UAE`/`EAU`/`Emiratos Árabes Unidos`, `Iran`/`Irán`, `Syria`/`Siria`, `Lebanon`/`Líbano`, `Turkey`/`Turquía`, `Yemen`, `Afghanistan`/`Afganistán`) y los plurales que el matcher no inflecta (`Embassies`/`Embajadas`, `Security Alerts`/`Alertas de seguridad`, `Middle East`/`Oriente Medio`). Motivo: el matcher es palabra-completa sin plurales, así que `Embassy` no matchea `Embassies`.
- Historia: se arreglaron comas faltantes (~líneas 1300 y 1606) que concatenaban conceptos de dos entradas (`"índice de fuerza relativaexchange"`, `"ética de la IAmodel"`).
- Bugs de datos residuales corregidos (2026-08): se eliminaron los `Capa`/`Capas` (mayúsculas) que quedaban en `geospatial` tras la limpieza previa —la minúscula se había borrado pero la mayúscula reintroducía `layer`/`layers` vía JARGON— y sus claves JARGON `capa`→`layer`/`Capa`→`Layer`/`capas`→`layers`/`Capas`→`Layers`. Se añadió `Financing`/`Financiación` al tema `financing` (el gerundio faltaba; `Financiación` y su traducción JARGON `Funding` quedan compartidos con `research`, ya que `financiación` también es término de investigación). Verificado con tests de integración (145 tests).
- Falsos positivos corregidos (revisión @explore de 2026-08): se eliminaron términos genéricos de una palabra que disparaban temas en texto cotidiano. Antes de tocar datos de nuevo, verificar impacto con tests de integración y considerar promocionar a frases en vez de borrar. Los términos eliminados: `near` (forma palabra, se mantiene `NEAR` acrónimo), `model`/`models`/`chatgpt` (ai), `Cell`/`Nature`/`Science`/`study`/`result`/`sample`/`method`/`theory`/`evidence` (+ ES) (research), `long`/`short`/`largo`/`corto`/`sube`/`cae`/`rally`/`drops`/`subida` (cryptocoins), `map`/`mapa`/`mapas`/`maps`/`layer`/`capa`/`capas` (geospatial), `mayor`/`Mayor`/`ABC`/`abc` (spain), y las claves JARGON `alcalde`→`mayor`/`Alcalde`→`Mayor`/`alcaldesa`→`mayor`/`Alcaldesa`→`Mayor`/`abc`→`ABC`. Se conservan las frases (`Long position`, `Mapa topográfico`, `Sample Size`).
## Estado de la revisión @explore

La revisión @explore (2026-08) encontró bugs, code smells y problemas de datos; los fixes se aplicaron y cubren con tests de regresión (145 tests). Resumen:

### Resuelto

- `core/cli.py`: `--keyword-weight` ahora se conecta con `tfidf_weight = 1 - keyword_weight` (los pesos suman 1; los scores ya no pasan de 1.0). También: `sys.stdin/stdout.reconfigure(encoding="utf-8")` para Windows (cp1252), fallback de codificación de archivos (utf-8 → cp1252 → latin-1), defaults mutables `topics`/`jargon` → `None`.
- `core/ensemble_scorer.py`: desempate determinista añadiendo `topic` como clave terciaria de ordenación (`(-score, -count, topic)`); validación de pesos en `[0, 1]`.
- `core/preprocessing.py`: límite de palabra ahora excluye `-`/`/` al final (`(?![\w/-])`) — `gpt-4` ya no matchea `gpt-4-turbo`; caches de regex acotados con `functools.lru_cache(maxsize=2048)`.
- Scorers (`keyword_scorer`/`tfidf_scorer`/`ensemble_scorer`): guarda de entrada `text or ""` (un `None` devuelve `[]`).
- `jargon_data.py`: eliminados los términos genéricos listados en la sección Datos.

### Pendiente (por decisión de diseño, no por bug)

- Rendimiento resuelto en Fase 1c: `scan_text()` tokeniza una vez y `TopicIndex.match(scan)` hace lookup en índice invertido (~40× más rápido; ~0.04 s por 68 KB con keyword vs. ~1 s por 35 KB antes).
- Fase 2a (stemming Snowball EN/ES): evaluada y se decidió no implementarla por ahora. La Fase 1a cubre plurales EN/ES y formas verbales EN conservadoras; los ejemplos analizados mostraron riesgos de falsos positivos y sobre-stemming en español. Reconsiderar solo si una evaluación de recall lo justifica. Fase 3 (embeddings/zero-shot) sigue en roadmap, sin iniciar.
- INFO (no urgentes): `exchange` (minúscula) es el único término de TOPICS sin equivalente en JARGON; constantes mágicas en `core/tfidf_scorer.py` (suavizado IDF); `TopicIndex.topics` ordenado alfabéticamente vs. orden de declaración de TOPICS; el CLI lee rutas arbitrarias del disco (ok para uso local, no para exponer como servicio).
