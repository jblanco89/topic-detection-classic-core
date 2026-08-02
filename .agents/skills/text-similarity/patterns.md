# Patterns

## Text Similarity Pipeline (word frequency + cosine)
- **When to use**: dependency-free, teachable, or constrained-environment similarity scoring between two texts.
- **How**: preprocess (lowercase → strip non-letters → remove stopwords) → tokenize → bag of words → word frequency `Nwi/Nw` → cosine similarity → print score.
- **Trade-offs**: simple and transparent; word-level only, so paraphrasing/reordering defeats it; no IDF weighting.

## Winnowing Fingerprint Pipeline
- **When to use**: fast plagiarism *indication* across large document sets — copy-paste and relocated words.
- **How**: preprocess (case folding, tokenizing, filtering, stemming) → build k-grams → hash each gram (ASCII) → slide a window of size w over hashes → keep smallest hash per window (ties → rightmost) → document fingerprint = set of kept hashes.
- **Trade-offs**: very fast and effective on verbatim/low-obfuscation plagiarism; cannot prove plagiarism; k/w choices strongly bias results; needs clean text input.

## K-gram Character Tokenization
- **When to use**: when word-level matching is too coarse and you need overlapping character-level tokens.
- **How**: slide a window of length k over the text one character at a time, producing k-length subsequences.
- **Trade-offs**: small k → high recall but noisy (common characters recur); large k → precise but low similarity scores (k=2 ≈ 40% vs k=10 ≈ 11% in the paper's corpus).

## Jaccard Set-Overlap Similarity
- **When to use**: comparing two sets of fingerprints/tokens where membership matters more than magnitude.
- **How**: `|A ∩ B| / |A ∪ B| × 100%`.
- **Trade-offs**: precision-friendly for no-rewrite plagiarism; ignores ordering and frequency; unlike cosine, it is not scale-invariant on dense sets.

## TF-IDF Recursive Keyword Clustering
- **When to use**: creating keyword-distinct subtopic clusters from training sentences for KNN topic detection.
- **How**: (1) find the word with the highest TF-IDF in the sentence set; (2) split into sentences containing vs not containing it; (3) recurse until the TF-IDF threshold is reached.
- **Trade-offs**: cheap, interpretable clusters; granularity controlled by threshold; degenerate if no strong keyword exists (sentence stays its own cluster).

## Recency-Weighted Dialogue History Scoring
- **When to use**: classifying short single utterances in a dialogue where context disambiguates the topic.
- **How**: group the current input X with the n preceding sentences; score `Rel = λ·Rel(X) + Σ λri·Rel(Xri)` with recency weights (e.g., 0.5/0.3/0.2 for −0/−1/−2).
- **Trade-offs**: lifts accuracy ~56–59% → ~77%; requires ordered dialogue data and a weight choice; equal weights (0.33) underperform time-series weights.

## KNN Relevance Classification
- **When to use**: high-precision, low-restriction baseline for text/document categorization.
- **How**: score input X against training vectors (inner-product/cosine on TF-IDF), rank, take top-k, and sum `Sim(X,Dj) × Pr(Cl|Dj)` per topic.
- **Trade-offs**: strong baseline, no training phase; per-input cost grows with corpus size; needs a labeled training set.
