# Cheatsheet

Decision rules, thresholds, and trade-offs distilled from the three papers.

## Choosing a similarity method

| Situation | Use | Why |
|---|---|---|
| Two full documents, direction matters more than length | Cosine similarity | Scale-invariant; simplest to implement |
| Two token/fingerprint sets, membership matters | Jaccard coefficient | Pure overlap ratio; precision-friendly |
| Plagiarism *indication*, large corpora, copy-paste | Winnowing fingerprints + Jaccard | Fast; reduces doc to compact hash set |
| Short single utterance in a dialogue | KNN + dialogue history | Single sentence alone is under-powered |
| Raw coordinate distance comparison | Euclidean / Manhattan | Baseline metrics |

## Setting Winnowing knobs (Ch 2)

- Smaller k-gram → **higher** similarity % (noisy; common characters recur). k=2 → ~40%.
- Larger k-gram → **lower** similarity % (strict). k=10 → ~11%.
- Rule: tune k **and** window together per corpus; neither alone is "correct".
- Rule: small k ≠ more accurate — it only matches more trivial character runs.
- Do not expect guarantees: Winnowing output is an indication; require manual checking for evidence.
- Precondition: clean input text — typos/errors break hashes and matching.

## KNN topic detection decisions (Ch 3)

- Feature vector: TF-IDF weights (not raw word counts) on VSM vectors.
- Similarity: inner-product/cosine `Σ xi·dij / (||X||₂ ||Dj||₂)`.
- Cluster granularity by data type:
  - Typical/short dialogues → one-sentence-per-cluster (feature words match directly).
  - Real-situation/messy dialogues → medium clusters (word sets, not single words, decide).
- Dialogue history: include 2–3 preceding sentences, recency-weighted.
  - (0.5, 0.3, 0.2) beats equal (0.33, 0.33, 0.33) — recent context matters more.
- Scoring: `Rel(Cl|X) = Σ_{top-k} Sim(X,Dj) × Pr(Cl|Dj)`; then blend with history weights.

## Preprocessing checklist (shared, Ch 1 & 2)

1. Lowercase / case-fold.
2. Strip punctuation and non-letter characters.
3. Remove stopwords.
4. (Winnowing) tokenize + stem to root words.
5. Only then tokenize/count/hash.

## Known failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| Similarity score inflated | Stopwords/punctuation not removed | Preprocess first |
| "Text" ≠ "text" splits similarity | No lowercasing | Case-fold before counting |
| Winnowing misses copies | k too large or dirty input | Lower k; clean text |
| Winnowing flags everything | k too small | Raise k |
| KNN misfires on utterances | Classified in isolation | Add recency-weighted history |
| Topic clusters useless | One giant cluster per topic | Recursive TF-IDF keyword split |

## Numbers to remember

- Cosine: 1 = similar, 0 = not similar. AlShammari example: 0.347 ≈ 35%.
- Jaccard (Winnowing, k=3, w=5 example): 40% and 33% pairings.
- Winnowing avg similarity by k: 2→40.0%, 3→23.9%, 4→14.3%, 5→14.1%, 8→11.9%, 9→11.5%, 10→11.2%.
- KNN topic detection accuracy: 56–59% (no history) → 70–72% (equal weights) → 76.7–77.0% (time-series weights).
- Cluster counts in evaluation: 13 (topic per cluster) … 8,457 (sentence per cluster).
