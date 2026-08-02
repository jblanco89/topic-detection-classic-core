# Ch 3: KNN + TF-IDF Clustering + Dialogue History for Topic Detection

**Source**: T. Nakata, T. Ikeda, S. Ando, A. Okumura, "Topic Detection Based on Dialogue History", ACL-02 Workshop on Speech-to-Speech Translation (2002), pp. 9–14.

## Core Idea

Detect the topic of a single spoken utterance in real time by combining k-nearest neighbor classification with two dialogue-specific extensions: (1) cluster training sentences into *subtopics* by TF-IDF so short utterances get more comparison keywords, and (2) weight a rolling *dialogue history* of the preceding sentences into the relevance score. Best result: 77.0% accuracy on real-situation dialogue with time-weighted history of three sentences.

## Frameworks Introduced

- **K-nearest neighbor (KNN) for topic detection**: classify an input sentence by scoring its TF-IDF vector against training sentences, then summing similarity over the top-k ranked sentences. Use as a high-precision, low-restriction baseline for text categorization (Yang 1994).
- **Relevance scoring with prior-weighted KNN**: `Rel(Cl | X) = Σ Sim(X, Dj) × Pr(Cl | Dj)` over the top-k sentences. Use to convert nearest-neighbor similarities into per-topic relevance.
- **TF-IDF Clustering (subtopics)**: recursively split a sentence set by the word with the highest TF-IDF value — sentences containing the keyword vs not — until the TF-IDF threshold is reached. Use to create many small, keyword-distinct clusters that give short inputs more words to match.
- **Time-weighted dialogue history**: score the input sentence together with the n preceding sentences, each weighted by recency. Use to track topic transitions dynamically instead of classifying each utterance in isolation.
- **Inner-product (cosine) similarity**: `Sim(X, Dj) = Σ xi·dij / (||X||₂ × ||Dj||₂)` on TF-IDF character vectors. Use as the vector-space similarity measure between sentences.

## Key Concepts

- **Topic**: defined as the *scene* (place or situation) of a conversation; used to select the scene condition in parallel-text translation.
- **Subtopic**: a smaller cluster of sentences within a topic (e.g., topic "Hotel" → subtopics "Checking In", "Room Service").
- **Dialogue history subset**: the current input sentence plus preceding sentences, treated as one group for relevance calculation.
- **Parallel-text based translation**: translating by retrieving a matching sentence from a parallel corpus — the application the topic detection serves.
- **Anaphora / ellipsis**: words replaced by references or omitted in following sentences — why single-sentence classification fails on dialogue.

## Mental Models

- Think of **subtopic clustering as keyword partitioning**: each recursive TF-IDF split creates clusters whose identity is "contains word W", giving every cluster a crisp set of feature words.
- Think of **dialogue history as context scaffolding**: the current utterance is often too short to classify, so you lean on the surrounding sentences for keywords.
- Think of **cluster granularity as the accuracy dial**: one-sentence-per-cluster wins on short, typical dialogues (feature words match directly); medium clusters win on messy, real-situation dialogues (word sets distinguish topics when no single strong word exists).
- Treat **KNN as the base model** and clustering + history as the two fixes for the "short, single-sentence" constraint of spoken dialogue.

## Anti-patterns

- **Classifying each utterance in isolation**: single sentences in dialogue are short with few keywords and word frequencies of mostly one — statistical methods fail; you must incorporate dialogue history.
- **Ignoring sentence order**: topics change frequently in dialogue; use time/order weighting so recent context dominates.
- **One large cluster per topic**: with many subtopics in one cluster, feature words become ineffective (the paper's lowest-accuracy case on typical data).
- **Using only lexical keyword triggers or domain dictionaries**: scene-dictionary and thesaurus methods fit written texts but not free, short spoken utterances.

## Code Examples

The paper gives formulas rather than code. The core computations:

```python
import math

# TF-IDF clustering (recursive keyword split)
def split_by_keyword(sentences):
    keyword = argmax_tfidf(sentences)          # word with highest TF-IDF
    with_kw   = [s for s in sentences if keyword in s]
    without_kw= [s for s in sentences if keyword not in s]
    return with_kw, without_kw                  # recurse until threshold

# Relevance of topic Cl for input X (KNN over top-k)
def relevance(X, training, k, topics):
    ranked = sorted(training,
                    key=lambda d: cosine_sim(X, d), reverse=True)[:k]
    return sum(cosine_sim(X, d) * prob_topic(d, topics) for d in ranked)

# Time-weighted dialogue history
def relevance_with_history(X, Xr1, Xr2, lambda_):
    return (lambda_[0] * relevance(X)
            + lambda_[1] * relevance(Xr1)
            + lambda_[2] * relevance(Xr2))
```

- **What it demonstrates**: relevance = sum of (similarity × topic prior) over nearest neighbors, then linearly combined with recency-weighted history sentences.

## Reference Tables

**Dialogue history weightings used in evaluation** (paper §4.4):

| History | weights (sentence 0, −1, −2) |
|---|---|
| Equal weights | (0.33, 0.33, 0.33) |
| Time-series weights | (0.5, 0.3, 0.2) |

**Accuracy results** (paper §5.3):

| Setting | Typical dialogues | Real-situation dialogues |
|---|---|---|
| Input sentence only | 59.2% | 56.0% |
| 3-sentence history, equal weights | 72.0% | 70.0% |
| 3-sentence history, time-series weights | 76.7% | **77.0%** |

**Cluster granularity findings** (§5.1–5.2): one-sentence-per-cluster best on typical dialogue data (short sentences, feature words match directly); medium-sized clusters slightly better on real-situation data (word sets resolve topics without a strong single feature word). Cluster counts observed: 13 (one topic per cluster) to 8,457 (one sentence per cluster); also 8,409 / 3,845 / 2,203 for small/medium/large thresholds.

## Key Takeaways

1. KNN over TF-IDF vectors is a strong, low-restriction baseline for topic detection.
2. Cluster training sentences into subtopics so short utterances have more keywords to match.
3. Always include a recency-weighted dialogue history — it lifts accuracy from ~56–59% to ~77% on real dialogue.
4. Match cluster granularity to data type: one-sentence clusters for typical short dialogues, medium clusters for messy real-situation speech.
5. Topic detection serves downstream NLP tasks: scene selection in translation, polysemy disambiguation, and speech-recognition word-dictionary selection.
6. Order matters: weight recent sentences higher (e.g., 0.5/0.3/0.2 beats equal 0.33 weights).

## Connects To

- **Ch 1 (Word frequency + cosine)**: shares TF-IDF vectors and cosine/inner-product similarity; Ch 1 uses plain word frequencies, Ch 3 uses TF-IDF weights.
- **Ch 2 (Winnowing/Jaccard)**: alternative similarity-scoring family (fingerprint-set Jaccard vs vector cosine); both are staged pipelines feeding a downstream percentage/classification.
- **Vector Space Model / TF-IDF**: Salton's VSM (also central to Ch 1) is the substrate; IDF weighting is what makes keyword clustering work here.
