# topic-detection-classic-core

Detección de temas (topic detection) en inglés y español para texto de noticias: dado un texto, identifica cuáles de 8 temas de dominio están presentes y los ordena por relevancia. Pensado para integrarse como **librería** en otro sistema, tanto en procesos por lotes como en **streaming** (cada noticia que llega se analiza y se difunde con sus temas). Basado en un vocabulario de jerga por tema (`jargon_data.py`), con matching robusto de palabras y acrónimos, tres scorers intercambiables y **cero dependencias** (solo stdlib, Python >= 3.10).

## Características

- **8 temas**: `cryptocoins`, `financing`, `international`, `spain`, `research`, `ai`, `geospatial`, `demographics`.
- **Inglés + español**: `JARGON` mapea términos ES → EN para enriquecer el índice.
- **Matching robusto**: límites de palabra reales (`near` no matchea `nearly`), acrónimos case-sensitive (`AI` no matchea `said`), plegado de diacríticos (`política` matchea `politica`), soporte de términos con dígitos (`IBEX 35`, `GPT-4`).
- **Tres scorers** tras un protocolo común (`TopicScorer`):
  - `KeywordTopicScorer` — cobertura: fracción de conceptos propios del tema presentes.
  - `TFIDFTopicScorer` — similitud coseno TF-IDF contra un pseudo-documento por tema (pondera términos discriminativos).
  - `EnsembleTopicScorer` — mezcla ponderada (normalizada al máximo) de ambos, con desempate determinista.
- **Multitema**: una publicación puede activar varios temas a la vez; la API devuelve todos los presentes.
- **Sin estado**: el filtro no guarda contexto entre llamadas → encaja en pipelines de streaming.
- **CLI con lotes**: texto inline, stdin o archivos `.txt`/`.md`/`.rst`/`.adoc`; salida legible o JSON.
- **Sin dependencias de ejecución**: usa solo la biblioteca estándar (Python >= 3.10); `setuptools` se requiere únicamente para construir e instalar el paquete.

## Cómo funciona

1. **Índice** (`build_index`): cada término de `TOPICS` se normaliza (NFC + plegado de diacríticos + minúsculas) y se clasifica como acrónimo (token ≥ 2 mayúsculas puras) o palabra/frase. `JARGON` añade las traducciones EN. Un concepto (p. ej. `Near`/`NEAR`) cuenta una sola vez y puede pertenecer a varios temas (p. ej. `exchange` → cryptocoins + financing).
2. **Matching**: los acrónimos se buscan case-sensitive sobre el texto original; las palabras/frases case-insensitive sobre el texto normalizado. `scan_text()` tokeniza el texto una vez y `TopicIndex.match` resuelve los conceptos por lookups en un índice invertido (~40× más rápido que el barrido regex por concepto).
3. **Scoring**:
   - Keyword: `coverage = conceptos propios matcheados / total de conceptos del tema`; se ordena por `(coverage, count)`.
   - TF-IDF: pseudo-documento por tema con IDF suavizado (`idf = log((1+N)/(1+df)) + 1`), TF sublineal del texto (`1 + log(count)`), normalización L2 y coseno.
   - Ensemble: normaliza al máximo los scores de cada sub-scorer (las escalas difieren: coverage 0–1 vs coseno 0–0.3) y combina con los pesos configurados.

## Relación con las skills de text-similarity

Este repositorio se desarrolló guiado por la skill `text-similarity` (destila 3 papers: AlShammari 2023 — frecuencia de palabras + coseno; Puspaningrum et al. 2020 — Winnowing/k-gram/Jaccard; Nakata et al. 2002 — KNN + clustering TF-IDF + historial de diálogo). Qué se aplicó y qué se descartó deliberadamente:

### Aplicado

| Concepto del skill | Dónde | Por qué |
|---|---|---|
| Preprocesamiento (minúsculas, limpiar puntuación, normalización) | `core/preprocessing.py` (`normalize_term`: NFC + plegado de diacríticos + minúsculas) | Corpus bilingüe ES/EN: `política` matchea `politica`; la misma normalización se aplica a términos e índice en el momento de puntuar. |
| Bag of words y deduplicación | `core/topic_scorer.py` (`Concept`): conceptos únicos por clave normalizada | `Near`/`NEAR` cuenta una vez; un concepto compartido (`exchange`) no infla el count de ambos temas. |
| Jaccard (solapamiento de conjuntos) | `core/keyword_scorer.py`: `coverage = |hits ∩ owned| / |owned|` | Cada tema es un conjunto de conceptos propios; la cobertura es la fracción presente en el texto, acotada 0–1. |
| TF-IDF + similitud coseno | `core/tfidf_scorer.py`: IDF suavizado `log((1+N)/(1+df)) + 1`, TF sublineal `1 + log(count)`, coseno sobre vectores L2 | Hay conceptos compartidos entre temas; el IDF pondera menos los no discriminativos y aporta un ranking por frecuencia/distintividad que la cobertura (puramente de conjuntos) no captura. |
| Tokenización en un paso + índice invertido | `core/preprocessing.py` (`scan_text`) + `core/topic_scorer.py` (`TopicIndex.match`) | Optimización de la etapa de tokenización (~40×): el texto se tokeniza una vez y los conceptos se resuelven por lookup de token. |

### No aplicado (decisión de alcance)

| Concepto del skill | Por qué no |
|---|---|
| Winnowing / k-gram / fingerprints / Rabin-Karp | Es detección de plagio documento-vs-documento; aquí se clasifica contra un léxico fijo de 8 temas, no se comparan documentos entre sí. Su mitad útil (Jaccard) sí está aplicada. |
| KNN + clustering TF-IDF + historial de diálogo | Requiere corpus etiquetado y contexto conversacional. Las noticias son entradas independientes y el diseño es léxico-céntrico (determinista e interpretable). |
| Stopwords | Inmunes por diseño: el matcher solo busca jerga, las function words jamás matchean; la curación del léxico sustituye a una lista de stopwords. |
| Stemming Snowball (Fase 2a) | Evaluado y deliberadamente **no implementado por ahora**: el análisis empírico mostró que el algoritmo ES puede romper familias (`minería→min`) y reintroducir falsos positivos que la Fase 1a bloquea (`granted→grant`). Se mantiene el matching aditivo con variantes conservadoras; reconsiderar stemming solo si una medición de recall lo justifica. |
| Embeddings / zero-shot | Requiere dependencias externas (viola la restricción stdlib-only); queda en el roadmap (Fase 3). |

## Uso como librería en otro repositorio

### Instalación

El repositorio incluye `pyproject.toml`; desde su raíz, instala el paquete con:

```powershell
python -m pip install .
```

La instalación no añade dependencias de ejecución e incluye tanto `core` como el módulo raíz `jargon_data`. También instala el comando `topic-detection`:

```powershell
topic-detection "Bitcoin and Ethereum" --json
```

Desde otro repositorio puedes instalarlo directamente desde GitHub:

```powershell
python -m pip install "topic-detection-classic-core @ git+https://github.com/jblanco89/topic-detection-classic-core.git"
```

### API mínima

```python
from jargon_data import JARGON, TOPICS
from core.topic_filter import TopicFilter

filt = TopicFilter.from_topics(TOPICS, JARGON)   # build del índice UNA vez (reutilizar)
scores = filt.score(text)                         # todos los temas presentes, ordenados
present = filt.present_topics(text, min_count=2, min_coverage=0.1)
top = filt.select_top(text, k=3)                  # los más presentes
```

`TopicScore` expone: `topic`, `coverage`, `count`, `score` y `matched_terms`.

### Temas y multitemas

Una publicación puede activar varios temas: `score`/`present_topics` devuelven **todos** los presentes (un concepto puede pertenecer a varios temas, p. ej. `exchange` → cryptocoins + financing). Usa `select_top(k=1)` para quedarte con el tema dominante, o todos los que superen los umbrales para multitema.

### Elegir scorer

```python
from core.keyword_scorer import KeywordTopicScorer    # por defecto
from core.tfidf_scorer import TFIDFTopicScorer
from core.ensemble_scorer import EnsembleTopicScorer

TopicFilter.from_topics(TOPICS, JARGON, scorer_factory=EnsembleTopicScorer)
```

- `keyword`: cobertura (inteligible, más rápida).
- `tfidf`: coseno, pondera términos distintivos.
- `ensemble`: mezcla ponderada (`keyword_weight` en `[0,1]`; tfidf = 1 − keyword_weight), con desempate determinista por nombre de tema. **Recomendado para uso estadístico**.

### Determinismo y versionado de datos

Para que los conteos sean comparables entre fechas, fija el scorer, los umbrales y la versión de los datos:

- Los cambios en `TOPICS`/`JARGON` alteran los **denominadores** de `coverage`; registra la versión de datos y la configuración de cada lote para comparar series.
- `jargon_data.DATA_VERSION` es un identificador SHA-256 determinista derivado de `TOPICS` y `JARGON`; `compute_data_version()` permite obtenerlo para diccionarios personalizados. Para incluir metadatos en cada resultado JSON usa `--meta`: contiene versión de datos, scorer, pesos y umbrales. Sin `--meta` se conserva el esquema JSON anterior.
- `EnsembleTopicScorer` desempata por nombre de tema → ranking reproducible.

## Caso de uso: streaming de noticias (analizar y difundir)

Escenario: una noticia llega (feed, broker, cola, webhook), se analiza y se difunde aguas abajo con sus temas. Como el filtro es **sin estado** (no guarda contexto entre llamadas), encaja en pipelines de streaming: cada mensaje se procesa de forma independiente y el resultado se emite al siguiente stage.

### Worker streaming con contador estadístico

```python
import json
import sys

from jargon_data import JARGON, TOPICS
from core.ensemble_scorer import EnsembleTopicScorer
from core.topic_filter import TopicFilter


class NewsStreamProcessor:
    """Analiza cada noticia y mantiene un contador de temas detectados."""

    def __init__(self, min_count: int = 1, min_coverage: float = 0.0,
                 min_score: float = 0.0) -> None:
        self._filt = TopicFilter.from_topics(
            TOPICS, JARGON, scorer_factory=EnsembleTopicScorer
        )
        self._min_count = min_count
        self._min_coverage = min_coverage
        self._min_score = min_score
        self._by_topic: dict[str, int] = {}   # doble conteo: una noticia puede tener varios temas
        self._publications = 0                # publicaciones reales procesadas
        self._untagged = 0                    # publicaciones sin ningún tema

    def process(self, publication: str) -> list[dict]:
        """Analiza la noticia, actualiza contadores y devuelve los temas a difundir."""
        self._publications += 1
        topics = self._filt.present_topics(
            publication,
            min_count=self._min_count,
            min_coverage=self._min_coverage,
            min_score=self._min_score,
        )
        if not topics:
            self._untagged += 1
            return []
        payload = []
        for s in topics:
            self._by_topic[s.topic] = self._by_topic.get(s.topic, 0) + 1
            payload.append({
                "topic": s.topic,
                "score": s.score,
                "coverage": s.coverage,
                "count": s.count,
                "matched": sorted(s.matched_terms),
            })
        return payload

    def snapshot(self) -> dict:
        return {
            "publications": self._publications,
            "untagged": self._untagged,
            "tagged": self._publications - self._untagged,
            "by_topic": self._by_topic,       # suma de by_topic > publications (multitema)
        }


def main() -> None:
    processor = NewsStreamProcessor(min_count=2)
    for raw in sys.stdin:                 # cada línea = una noticia (tu broker/cola)
        publication = raw.strip()
        if not publication:
            continue
        topics = processor.process(publication)
        if not topics:
            continue                      # sin temas: no difundir (o mandar al bucket "sin tema")
        record = {"publication": publication, "topics": topics}
        print(json.dumps(record, ensure_ascii=False), flush=True)  # difundir aguas abajo
```

En producción, sustituye `sys.stdin` por la lectura de tu broker/cola (Kafka, Redis Streams, RabbitMQ, cola de DB, webhook) y el `print(..., flush=True)` por la emisión al siguiente stage (topic de salida, índice, webhook, almacén estadístico). `snapshot()` se puede volcar periódicamente como métrica (conteo por tema, % de publicaciones sin tema).

### Protocolo de conteo (importante para estadísticas)

- **Top-1 vs multitema**: si cuentas todos los temas presentes, la suma de conteos **no** es el número de publicaciones (una noticia puede tener varios temas). Decide por adelantado: contar solo `select_top(k=1)` (la suma = nº de publicaciones) o todos los que superen umbral (multitema, con doble conteo).
- **Bucket "sin tema"**: las publicaciones que devuelven `[]` son falsos negativos, no ruido; cuéntalas aparte (`_untagged`). Un `untagged` alto indica que el léxico de `TOPICS` necesita más cobertura.
- **Umbrales**: `min_count=2` reduce ruido (una sola coincidencia puede ser ambigua); `min_coverage`/`min_score` filtran temas marginales.

### Rendimiento y concurrencia

- Para streaming con la API, crea `TopicFilter.from_topics` una sola vez y reutilízalo. `core.cli.run()` también cachea perezosamente el índice predeterminado (`TOPICS`/`JARGON`) y lo reconstruye si cambia el contenido de esos datos.
- Matching ~0.04 s por 68 KB (keyword): suficiente para procesar noticias una a una.
- Python puro + GIL: los threads no escalan para trabajo CPU-bound. Para caudales altos usa un proceso por worker o `ProcessPoolExecutor` (cada worker con su propia instancia del filtro).
- La entrada ya debe ser texto decodificado; el fallback de codificación (utf-8 → cp1252 → latin-1) que usa el CLI para archivos está en `core/cli.py` y se puede reutilizar en tu integración.

## Uso (CLI)

```powershell
# Texto inline
python -m core.cli "Bitcoin and Ethereum rallied as BTC broke resistance on the exchange"
# source: <inline>
#   1. cryptocoins (score=1.000 coverage=0.020 count=5)

# Elegir scorer y k
python -m core.cli "El Congreso de los Diputados debatió el IVA" --scorer tfidf --k 2

# Salida JSON (por lotes / integración)
python -m core.cli "El Congreso de los Diputados debatió el IVA" --scorer tfidf --k 2 --json

# JSON con metadatos para registrar resultados estadísticos
python -m core.cli "Bitcoin y Ethereum" --json --meta --keyword-weight 0.7 --min-count 2

# Archivos de texto (se detectan por extensión)
python -m core.cli notas.md informe.txt

# Leer desde stdin
Get-Content notas.txt | python -m core.cli -
```

### Opciones

| Opción | Descripción | Defecto |
|---|---|---|
| `inputs` | Texto, `-` (stdin) o rutas a `.txt`/`.md`/`.rst`/`.adoc` | — |
| `--scorer` | `ensemble`, `keyword` o `tfidf` | `ensemble` |
| `--k` | Top-N temas por entrada | `3` |
| `--min-coverage` | Fracción mínima de conceptos propios | `0.0` |
| `--min-count` | Conceptos distintos mínimos | `1` |
| `--min-score` | Score mínimo | `0.0` |
| `--keyword-weight` | Peso del sub-scorer keyword en el ensemble (tfidf = 1 − este) | `0.5` |
| `--json` | Emitir JSON en vez de texto | off |
| `--meta` | Añadir versión de datos y configuración por resultado (requiere `--json`) | off |

> En PowerShell usa comillas simples (`'...'`) si el texto contiene `$` (PowerShell interpola `$variable` dentro de comillas dobles).

## Datos (`jargon_data.py`)

- `TOPICS`: dict `tema → lista de términos` (8 temas, 1.036 términos sin duplicados normalizados dentro de cada tema).
- `JARGON`: dict ES → EN para enriquecer el índice (910 entradas; se eliminaron 281 entradas totalmente huérfanas). Las 5 traducciones activas que añaden conceptos fuera de `TOPICS` están permitidas explícitamente y cubiertas por tests.
- `DATA_VERSION`: SHA-256 reproducible del contenido actual de `TOPICS` y `JARGON`; usa `compute_data_version(topics, jargon)` para datos personalizados.
- **Falsos positivos corregidos**: en 2026-08 se eliminaron términos genéricos de una sola palabra que disparaban temas en texto cotidiano (`near`, `model`, `Cell`/`Nature`/`Science`, `study`, `result`, `map`/`mapa`, `layer`, `long`/`short`/`sube`/`rally`, `mayor`, `ABC`, ...). Se conservan las frases (`Long position`, `Mapa topográfico`, `Sample Size`). Ver AGENTS.md para la lista completa.

## Matching relajado (Fase 1)

El matcher exacto se mantiene intacto; sobre él se añaden tres relajaciones que no cambian denominadores de coverage ni counts:

- **Variantes morfológicas** (`core/variants.py`): cada forma de una sola palabra recibe plurales EN/ES y formas verbales EN conservadoras (`Migrant` → `Migrants`, `token` → `tokens`), con denylists para bases ambiguas (`turkeys`, `jordans`, `llamas`, `prompted`, `granted`, `biased`, `marketing`, ...).
- **Acrónimos en minúscula contextuales**: `ai`/`near` solo matchean si otro concepto del mismo tema ya matcheó (co-ocurrencia), preservando que `near` aislado nunca dispara.
- **Matching en un paso** (`scan_text()` + índice invertido): el texto se tokeniza una vez y los conceptos se resuelven por token (~40× más rápido; ~0.04 s por 68 KB con keyword).

## Tests

```powershell
python -m unittest discover -s tests -v
```

145 tests en `tests/` cubren normalización y límites de palabra, integridad de `TOPICS`/`JARGON`, indexado/deduplicación, variantes morfológicas, los tres scorers, la fachada `TopicFilter` y el CLI (incluidos tests de integración con los datos reales).

## Licencia

El código original, los datos `TOPICS`/`JARGON` y la documentación propia se publican bajo MIT (ver `LICENSE`). Los PDF de artículos de terceros bajo `similarity-texts/` no están cubiertos por esa licencia; consulta los derechos y términos de sus respectivos titulares antes de redistribuirlos.

## Estructura

```
jargon_data.py        datos: TOPICS + JARGON
core/
  preprocessing.py    normalización y matching (límites, acrónimos)
  topic_scorer.py     TopicScore, protocolo TopicScorer, Concept, TopicIndex
  keyword_scorer.py   KeywordTopicScorer (cobertura) y build_index()
  tfidf_scorer.py     TFIDFTopicScorer (coseno TF-IDF)
  ensemble_scorer.py  EnsembleTopicScorer (mezcla ponderada)
  variants.py         variantes morfológicas conservadoras (Fase 1a)
  topic_filter.py     TopicFilter (fachada pública)
  cli.py              CLI y procesamiento por lotes
tests/                suite unittest
```
