---
name: text-similarity
description: "Knowledge base from three papers on text similarity and plagiarism/topic detection. Use when applying word-frequency + cosine similarity, the Winnowing algorithm (k-gram hashing, windowing, fingerprints) with the Jaccard coefficient, or KNN topic detection with TF-IDF clustering and dialogue history."
---

<!-- argument-hint: [topic, framework name, or chapter number] -->

# Text Similarity — Word Frequency, Winnowing, and KNN Topic Detection
**Sources**: AlShammari (IJCA 2023) · Puspaningrum et al. (IOP 2020) · Nakata et al. (ACL 2002) | **Pages**: ~19 | **Chapters**: 3 | **Generated**: 2026-08-02

## How to Use This Skill

- **Without arguments** — load core frameworks for reference
- **With a topic** — ask about `winnowing`, `jaccard`, `cosine`, `k-gram`, `fingerprint`, `knn`, `topic detection`, `preprocessing`, or another indexed topic; I find and read the relevant chapter
- **With chapter** — ask for `ch01` (cosine), `ch02` (winnowing), or `ch03` (KNN topic detection); I load that chapter
- **Browse** — ask "what chapters do you have?" to see the full index

When you ask about a topic not covered in Core Frameworks below, I will read the relevant chapter file before answering.

---

## Core Frameworks & Mental Models

### Similarity pipeline (AlShammari, Ch 1)
- **Use the six-step pipeline when** you need dependency-free text similarity: preprocess → list of words → bag of words → word frequency → cosine similarity → score.
- **Use word frequency when** you need word importance: `freq(wi) = Nwi / Nw` (occurrences ÷ total words). This is the baseline TF-IDF later improves on.
- **Use cosine similarity when** comparing two documents where direction (angle) matters more than length: `cos(θ) = Σ ai·bi / (√Σai² √Σbi²)`, output 0–1 (1 = similar, 0 = not).
- **Prefer TF-IDF over raw frequency when** common words would otherwise dominate; IDF (Sparck-Jones) down-weights terms common across documents.
- **Rule:** always preprocess before counting — lowercase, strip punctuation, remove stopwords, or the score is meaningless.
- **Metric choice:** cosine for direction, Jaccard for set overlap, Euclidean/Manhattan for coordinate distances.

### Winnowing + Jaccard (Puspaningrum, Ch 2)
- **Use Winnowing when** you need fast plagiarism *indication* on large document sets: preprocess → k-gram → hash → window → fingerprint → Jaccard %.
- **Fingerprint rule:** within each window of hashes, keep the smallest value; on ties pick the value to the right. The kept hashes are the document's fingerprint.
- **Use the Jaccard coefficient when** scoring fingerprint overlap: `|A ∩ B| / |A ∪ B| × 100%`. Precision-friendly for no-rewrite / low-obfuscation plagiarism.
- **Tune k and window together:** smaller k → higher similarity % (noisy), larger k → lower % (strict). Observed: k=2 → ~40%, k=10 → ~11% average. A low k does *not* mean more accurate.
- **Rule:** Winnowing output is an *indication*, never proof — requires further manual checking. Needs clean, typo-free text input.

### KNN topic detection (Nakata, Ch 3)
- **Use KNN when** you need a high-precision, low-restriction baseline for text categorization: score input vs training on TF-IDF vectors, take top-k, `Rel(Cl|X) = Σ Sim(X,Dj) × Pr(Cl|Dj)`.
- **Use TF-IDF recursive keyword clustering when** short inputs need more comparison words: split sentences by highest-TF-IDF word until a threshold; builds subtopics.
- **Use recency-weighted dialogue history when** classifying single short utterances: blend the input with preceding sentences, weighted by recency (e.g., 0.5/0.3/0.2 beats equal 0.33).
- **Match cluster granularity to data:** one-sentence-per-cluster for typical short dialogues; medium clusters for messy real-situation dialogue. Accuracy: ~56–59% alone → ~77% with time-weighted 3-sentence history.

### Shared foundations
- **Vector Space Model:** once text is a vector of weights, similarity is plain vector math (Salton lineage — SMART, VSM, TF-IDF).
- **Preprocessing checklist:** case-fold → strip punctuation → stopwords → (Winnowing) tokenize + stem.
- **Thinking tools:** think of cosine as *angle not length*; k-gram as *resolution knob*; Jaccard as *overlap ratio*; fingerprinting as *lossy but fast*; dialogue history as *context scaffolding*.

---

## Chapter Index

| # | Title | Key Frameworks |
|---|-------|----------------|
| [ch01](chapters/ch01-word-frequency-cosine-similarity.md) | Word Frequency + Cosine Similarity in Python | six-step pipeline, word frequency, cosine similarity, VSM |
| [ch02](chapters/ch02-winnowing-kgram-jaccard.md) | Winnowing + K-gram + Jaccard Plagiarism Detection | Winnowing, k-gram, windowing, fingerprints, Jaccard |
| [ch03](chapters/ch03-knn-topic-detection.md) | KNN + TF-IDF Clustering + Dialogue History Topic Detection | KNN, TF-IDF clustering, recency-weighted history |

## Topic Index

- **Bag of Words** → ch01
- **Case folding / tokenizing / filtering / stemming** → ch01, ch02
- **Cosine similarity** → ch01, ch03
- **Dialogue history** → ch03
- **Euclidean / Manhattan distance** → ch01
- **Fingerprints** → ch02
- **Hashing** → ch02
- **Inverse Document Frequency / TF-IDF** → ch01, ch03
- **Jaccard coefficient / distance** → ch01, ch02
- **K-gram** → ch02
- **K-nearest neighbor (KNN)** → ch03
- **Plagiarism detection** → ch02
- **Preprocessing** → ch01, ch02
- **Rabin-Karp** → ch02
- **Relevance score / clustering** → ch03
- **Stopwords** → ch01, ch02
- **Subtopic / topic / scene** → ch03
- **Text similarity pipeline** → ch01
- **Vector Space Model (VSM)** → ch01, ch03
- **Winnowing algorithm** → ch02
- **Word frequency** → ch01

## Supporting Files

- [glossary.md](glossary.md) — all key terms with definitions
- [patterns.md](patterns.md) — all techniques and design patterns
- [cheatsheet.md](cheatsheet.md) — quick reference tables and decision guides

---

## Scope & Limits

This skill covers the three source papers only: word-frequency/cosine similarity, Winnowing fingerprint plagiarism detection, and KNN topic detection with dialogue history. For hands-on implementation in your codebase, combine with project-specific tools. For topics beyond these papers, check related skills or ask the agent directly.
